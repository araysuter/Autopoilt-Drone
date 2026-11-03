"""Mixed-source sampling and weights-only child run recovery."""
import hashlib
import json
import shutil
import signal
from unittest.mock import patch

import numpy as np
import pytest
import torch

from drone_nav import planner_training as training
from drone_nav.mixed_data import MixedPlannerDataset, ValidExpertDataset, initialization_lineage, load_plan, validate_sources
from test_planner_training import setup, arguments, read


def clone_pair(pair, root, seeds=(2000, 3000)):
    result = []
    for original, seed in zip(pair, seeds):
        directory = root / original.parent.name
        shutil.copytree(original.parent, directory)
        path = directory / "manifest.json"
        manifest = json.loads(path.read_text())
        manifest["episodes"][0].update(seed=seed, scene_id=f"grove:{seed}")
        path.write_text(json.dumps(manifest))
        result.append(path)
    return result


def make_plan(path, old, new):
    value = {"schema": "planner-dataset-plan-v1", "sources": [
        {"name": name, "weight": .5, "train_data": str(pair[0]), "val_data": str(pair[1])}
        for name, pair in (("old", old), ("new", new))]}
    path.write_text(json.dumps(value))
    return path


def plan_arguments(pair, run, plan):
    return ["--dataset-plan", str(plan), *arguments(pair, run)[4:], "--warmup-epochs", "0", "--checkpoint-seconds", "0"]


def test_mixed_epoch_has_exact_source_balance_and_stable_resume_order():
    class Dataset:
        def __init__(self, n, value):
            self.n, self.value = n, value
            self.manifest = {"episodes": [{"n": n, "scene_id": str(value)}]}
            self.scene_ids, self.manifest_hash = {str(value)}, str(value)
        def __len__(self): return self.n
        def batch(self, ids): return tuple(np.full((len(ids), 2), self.value, np.float32) for _ in range(3))
    mixed = MixedPlannerDataset([Dataset(3, 1), Dataset(9, 2)], ["old", "new"], [.5, .5])
    order = mixed.epoch_order(17)
    assert (order < 3).sum() == (order >= 3).sum() == 6
    np.testing.assert_array_equal(order, mixed.epoch_order(17))
    assert not np.array_equal(order, mixed.epoch_order(18))
    # Three old rows each appear twice; new source is sampled without replacement.
    np.testing.assert_array_equal(np.bincount(order[order < 3]), [2, 2, 2])
    assert len(set(order[order >= 3])) == 6
    values = mixed.batch([10, 1, 8, 0])[0][:, 0]
    np.testing.assert_array_equal(values, [2, 1, 2, 1])


def test_init_checkpoint_resets_optimizer_counters_and_immediately_finetunes(setup, tmp_path):
    parent, child = tmp_path / "parent", tmp_path / "child"
    training.main(arguments(setup, parent))
    previous = read(parent)
    original = torch.optim.AdamW.step
    observed = []
    def interrupt(optimizer, *args, **kwargs):
        assert not optimizer.state  # No prior momentum, variance or Adam step counter.
        groups = optimizer.param_groups
        for parameter, (_, expected) in zip(groups[0]["params"], [(k, v) for k, v in previous["model"].items() if k.startswith("head.")]):
            assert torch.equal(parameter.detach(), expected)
        assert all(parameter.requires_grad for parameter in groups[1]["params"])
        observed.append(True)
        result = original(optimizer, *args, **kwargs)
        signal.raise_signal(signal.SIGTERM)
        return result
    argv = arguments(setup, child) + ["--init-checkpoint", str(parent / "latest.pt"), "--warmup-epochs", "0", "--checkpoint-seconds", "0"]
    with patch.object(torch.optim.AdamW, "step", interrupt):
        assert training.main(argv) == 2
    child_checkpoint = read(child)
    assert observed and child_checkpoint["epoch"] == 0 and child_checkpoint["batch_offset"] == 2
    assert child_checkpoint["best_eval_mse"] == float("inf")
    assert child_checkpoint["initialization"]["parent_epoch"] == 2
    assert child_checkpoint["initialization"]["weights_only"] is True
    assert all(state["step"].item() == 1 for state in child_checkpoint["optimizer"]["state"].values())
    # Parent is unnecessary after initialization, and ordinary resume remains exact/strict.
    resume_args = arguments(setup, child) + ["--warmup-epochs", "0", "--checkpoint-seconds", "0", "--resume", str(child / "latest.pt")]
    assert training.main(resume_args) == 0
    with pytest.raises(ValueError, match="Resume identity differs"):
        training.main(resume_args + ["--head-learning-rate", ".123"])


def test_mixed_training_interrupted_resume_exact_and_source_metrics(setup, tmp_path):
    new = clone_pair(setup, tmp_path / "new")
    plan = make_plan(tmp_path / "plan.json", setup, new)
    full, resumed = tmp_path / "full", tmp_path / "resumed"
    assert training.main(plan_arguments(setup, full, plan)) == 0
    original = torch.optim.AdamW.step
    def interrupt(optimizer, *args, **kwargs):
        result = original(optimizer, *args, **kwargs)
        signal.raise_signal(signal.SIGTERM)
        return result
    with patch.object(torch.optim.AdamW, "step", interrupt):
        assert training.main(plan_arguments(setup, resumed, plan)) == 2
    assert training.main(plan_arguments(setup, resumed, plan) + ["--resume", str(resumed / "latest.pt")]) == 0
    expected, actual = read(full), read(resumed)
    for key, value in expected["model"].items():
        assert torch.equal(value, actual["model"][key])
    for key, state in expected["optimizer"]["state"].items():
        for name, value in state.items():
            assert torch.equal(value, actual["optimizer"]["state"][key][name])
    assert torch.equal(expected["rng_torch"], actual["rng_torch"])
    metrics = [json.loads(row) for row in (resumed / "metrics.jsonl").read_text().splitlines()]
    assert set(metrics[0]["validation_sources"]) == {"old", "new"}
    assert all(row["samples"] == 4 for row in metrics[0]["validation_sources"].values())
    assert actual["train_scene_seeds"] == [0, 2000]


def test_global_split_overlap_and_duplicate_sources_are_rejected(setup, tmp_path):
    new = clone_pair(setup, tmp_path / "new", seeds=(1000, 3000))
    plan = make_plan(tmp_path / "plan.json", setup, new)
    _, sources = load_plan(plan)
    with pytest.raises(ValueError, match="sets overlap"):
        validate_sources(sources, training.validate_pair)
    make_plan(plan, setup, setup)
    _, sources = load_plan(plan)
    with pytest.raises(ValueError, match="duplicate"):
        validate_sources(sources, training.validate_pair)


def test_lineage_parent_split_reservations_and_exact_historical_hash(setup, tmp_path):
    parent = tmp_path / "parent"
    # Historical data was collected with an earlier actor checkpoint.
    for path in setup:
        manifest = json.loads(path.read_text())
        manifest["corrective_parent_checkpoint_sha256"] = "old-actor"
        path.write_text(json.dumps(manifest))
    training.main(arguments(setup, parent))
    checkpoint = read(parent)
    source = [{"train_data": setup[0], "val_data": setup[1]}]
    pairs = [training.validate_pair(*setup)]
    lineage = initialization_lineage(checkpoint, parent / "latest.pt", {}, pairs, source)
    assert lineage["reserved_train_scene_seeds"] == [0]
    changed = clone_pair(setup, tmp_path / "changed")
    with pytest.raises(ValueError, match="parent checkpoint SHA256"):
        initialization_lineage(checkpoint, parent / "latest.pt", {}, [training.validate_pair(*changed)],
                               [{"train_data": changed[0], "val_data": changed[1]}])
    checkpoint["test_scene_seeds"] = [2000, 2001]
    fresh = clone_pair(setup, tmp_path / "fresh")
    for path in fresh:
        manifest = json.loads(path.read_text())
        manifest.pop("corrective_parent_checkpoint_sha256")
        path.write_text(json.dumps(manifest))
    pair = [training.validate_pair(*fresh)]
    sources = [{"train_data": fresh[0], "val_data": fresh[1]}]
    with pytest.raises(ValueError, match="reserved test"):
        initialization_lineage(checkpoint, parent / "latest.pt", {}, pair, sources)
    lineage = initialization_lineage(checkpoint, parent / "latest.pt", {"retired_test_scene_seeds": [2000]}, pair, sources)
    assert lineage["reserved_test_scene_seeds"] == [2001]
    assert lineage["retired_test_scene_seeds"] == [2000]
    overlapping = clone_pair(setup, tmp_path / "overlap", seeds=(1000, 3000))
    with pytest.raises(ValueError, match="prior opposite split"):
        initialization_lineage(checkpoint, parent / "latest.pt", {}, [training.validate_pair(*overlapping)],
                               [{"train_data": overlapping[0], "val_data": overlapping[1]}])


def test_explicit_validity_mask_excludes_invalid_labels_retains_failed_episode(setup, tmp_path):
    from drone_nav.planner_data import PlannerDataset
    source = PlannerDataset(setup[0])
    episode = source.manifest["episodes"][0]
    mask = np.array([True, False, True, False])
    np.save(source.path.parent / "valid.npy", mask)
    episode.update(expert_valid="valid.npy", collection_mode="corrective", outcome={"success": False})
    view = ValidExpertDataset(source)
    assert len(view) == 2 and len(view.manifest["episodes"]) == 1
    assert view.validity_audit["excluded_samples"] == 2
    np.testing.assert_array_equal(view.batch([1, 0])[1], source.batch([2, 0])[1])


def test_trainer_completes_with_pending_nas_mirror(setup, tmp_path, monkeypatch):
    import drone_nav.checkpoint_mirror as mirror_module
    pending = {"state": "pending", "error": "NAS unavailable", "pending": {"latest.pt": 1}}
    calls = []
    class Mirror:
        def __init__(self, run, nas): pass
        def enqueue(self, target, metadata=()):
            assert target.is_file() and all(path.is_file() for path in metadata)
            calls.append(target.name)
        def report(self): return pending
        def close(self, timeout_seconds):
            assert timeout_seconds <= 5
            return pending
    monkeypatch.setattr(mirror_module, "CheckpointMirror", Mirror)
    nas = tmp_path / "nas"
    nas.mkdir()
    monkeypatch.setattr(training, "mounted_nas", lambda path: nas)
    run = tmp_path / "mirrored"
    assert training.main(arguments(setup, run) + ["--nas-root", str(nas), "--checkpoint-seconds", "0"]) == 0
    assert "latest.pt" in calls and "best.pt" in calls
    status = json.loads((run / "heartbeat.json").read_text())
    assert status["status"] == "complete" and status["nas_mirror"] == pending
    assert read(run)["epoch"] == 2


@pytest.mark.parametrize("mode", ["mmap", "compressed-ram"])
def test_training_masked_rows_matches_only_valid_rows(setup, tmp_path, monkeypatch, mode):
    from drone_nav.memory_guard import MemoryGuard
    from test_planner_training import healthy_memory
    monkeypatch.setattr(training, "MemoryGuard", lambda **kwargs: MemoryGuard(snapshot_fn=healthy_memory, **kwargs))
    selected = clone_pair(setup, tmp_path / "selected-data")
    for original, manual in zip(setup, selected):
        manifest = json.loads(original.read_text())
        episode = manifest["episodes"][0]
        episode.update(collection_mode="corrective", outcome={"success": False},
                       expert_valid="expert_valid.npy", expert_status="expert_status.npy",
                       valid_expert_samples=2, invalid_expert_samples=2,
                       expert_status_legend={"0": "valid", "1": "no_expert_route"},
                       expert_status_validity={"0": True, "1": False},
                       expert_status_counts={"valid": 2, "no_expert_route": 2})
        for key, values in (("expert_valid", np.array([True, False, True, False])),
                            ("expert_status", np.array([0, 1, 0, 1], dtype=np.uint8))):
            target = original.parent / episode[key]
            np.save(target, values)
            episode["hashes"][key] = hashlib.sha256(target.read_bytes()).hexdigest()
        original.write_text(json.dumps(manifest))
        manual_manifest = json.loads(manual.read_text())
        manual_episode = manual_manifest["episodes"][0]
        manual_episode.update(n=2, collection_mode="corrective", outcome={"success": False})
        for key in ("frames", "states", "targets", "timestamps"):
            target = manual.parent / manual_episode[key]
            values = np.load(target)[[0, 2]] if key != "timestamps" else np.arange(2, dtype=np.float64) / 10
            np.save(target, values)
            manual_episode["hashes"][key] = hashlib.sha256(target.read_bytes()).hexdigest()
        manual_manifest["n"] = 2
        manual.write_text(json.dumps(manual_manifest))
    filtered, expected = tmp_path / "filtered", tmp_path / "expected"
    extra = ["--data-residency", mode, "--exclude-failed-experts"]
    assert training.main(arguments(setup, filtered) + extra) == 0
    assert training.main(arguments(selected, expected) + extra) == 0
    actual, manual = read(filtered), read(expected)
    for key, value in actual["model"].items():
        assert torch.equal(value, manual["model"][key])
    audit = actual["data_selection"]["train"]
    assert audit["expert_validity"]["excluded_samples"] == 2
    assert audit["retained_failed_corrective_episode_count"] == 1
