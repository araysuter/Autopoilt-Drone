"""Trainer recovery/provenance checks with a tiny explicit CPU test double.

The production CLI still requires MPS; these tests do not claim device proof.
"""
import json
import hashlib
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from torch import nn

from drone_nav import temporal_training as training
from drone_nav.temporal_data import CACHE_SCHEMA, encoder_implementation_sha256, sha256
from drone_nav.planner_sim import planner_settings

SETTINGS = planner_settings("diverse20-v1")
SETTINGS_HASH = hashlib.sha256(json.dumps(SETTINGS, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


class TinyTemporal(nn.Module):
    def __init__(self):
        super().__init__()
        self.parent = nn.Linear(2, 9)
        self.parent.requires_grad_(False)
        self.residual = nn.Linear(2, 9)
        nn.init.zeros_(self.residual.weight)
        nn.init.zeros_(self.residual.bias)
        self.parent_hash = None

    def load_parent(self, parent, *, checkpoint_sha256):
        self.parent.load_state_dict(parent["model"])
        self.parent_hash = checkpoint_sha256

    def parameter_metadata(self):
        return {"encoder_sha256": "test-encoder", "parent_checkpoint_sha256": self.parent_hash}

    def forward_features(self, features, states, lengths):
        inputs = features[torch.arange(len(features)), lengths - 1, :2]
        return (self.parent(inputs) + self.residual(inputs)).reshape(-1, 3, 3)


class Guard:
    def __init__(self, **kwargs):
        self.baseline = kwargs.get("baseline") or {"swapouts": 0}
        self.latest = dict(self.baseline)

    def check(self, **kwargs):
        return self.latest

    def preflight(self, *args, **kwargs):
        return 64 * 1024**3

    def report(self):
        return {"baseline": self.baseline, "latest": self.latest}


def cache(root, name, parent_hash, seed):
    root.mkdir()
    count = 4
    rng = np.random.default_rng(seed)
    arrays = {"features": rng.normal(size=(count, 3840)).astype(np.float32),
              "states": np.zeros((count, 13), np.float32),
              "targets": rng.normal(0, .2, (count, 3, 3)).astype(np.float32),
              "timestamps": np.arange(count, dtype=np.float64) / 10,
              "mask": np.ones(count, dtype=np.bool_)}
    episode = {"scene_id": f"scene-{seed}", "seed": seed, "n": count, "included_count": count, "hashes": {}}
    for key, value in arrays.items():
        path = root / f"{key}.npy"
        np.save(path, value)
        episode[key] = path.name
        episode["hashes"][key] = sha256(path)
    split = "validation" if name.endswith("validation") else "train"
    manifest = {"schema_version": CACHE_SCHEMA, "source_name": name, "split": split,
                "encode_implementation_sha256": encoder_implementation_sha256(),
                "status": "complete", "feature_dim": 3840, "feature_dtype": "float32",
                "context_length": 16, "sample_hz": 10, "state_dim": 13,
                "parent_checkpoint_sha256": parent_hash, "encoder_sha256": "test-encoder",
                "source_environment_metadata": SETTINGS, "source_contract_hash": SETTINGS_HASH,
                "n": count, "included_count": count, "episodes": [episode]}
    path = root / "manifest.json"
    path.write_text(json.dumps(manifest))
    return path


@pytest.fixture
def setup(tmp_path, monkeypatch):
    monkeypatch.setattr(training, "require_mps", lambda: torch.device("cpu"))
    monkeypatch.setattr(training, "MemoryGuard", Guard)
    monkeypatch.setattr(training, "TemporalWaypointPlanner", TinyTemporal)
    monkeypatch.setattr(training, "load_temporal_state", lambda model, saved: model.load_state_dict(saved["model"]))
    monkeypatch.setattr(training, "source_identity", lambda: {"git_revision": "test", "source_sha256": {"trainer": "fixed"}})
    parent = tmp_path / "parent.pt"
    torch.manual_seed(5)
    torch.save({"model_contract": training.PARENT_MODEL_CONTRACT, "model": TinyTemporal().parent.state_dict(),
                "environment_metadata": SETTINGS, "contract_hash": SETTINGS_HASH,
                "train_scene_seeds": [1, 3], "validation_scene_seeds": [2, 4],
                "reserved_test_scene_seeds": [550000]}, parent)
    paths = [cache(tmp_path / f"cache-{index}", name, sha256(parent), index + 100)
             for index, name in enumerate(("original_train", "corrective_train", "original_validation", "corrective_validation"))]
    def arguments(run):
        return ["--parent-checkpoint", str(parent), "--train-cache", str(paths[0]), "--train-cache", str(paths[1]),
                "--val-cache", str(paths[2]), "--val-cache", str(paths[3]), "--run-dir", str(run),
                "--batch-size", "2", "--threads", "1", "--allow-local-smoke"]
    return arguments, parent, paths


def read(run):
    return torch.load(run / "latest.pt", map_location="cpu", weights_only=False)


def test_interrupted_resume_exactly_matches_uninterrupted(setup, tmp_path):
    arguments, _, _ = setup
    full, resumed = tmp_path / "full", tmp_path / "resumed"
    assert training.main(arguments(full)) == 0
    assert training.main(arguments(resumed) + ["--stop-after-updates", "1"]) == 2
    partial = read(resumed)
    assert partial["epoch"] == 0 and partial["batch_offset"] == 2
    assert partial["update_evidence"]["frozen_unchanged"]
    assert partial["update_evidence"]["temporal_updated"]
    assert training.main(arguments(resumed) + ["--resume", str(resumed / "latest.pt")]) == 0
    a, b = read(full), read(resumed)
    for name in a["model"]:
        assert torch.equal(a["model"][name], b["model"][name]), name
    for index in a["optimizer"]["state"]:
        for name, value in a["optimizer"]["state"][index].items():
            assert torch.equal(value, b["optimizer"]["state"][index][name])
    assert torch.equal(a["rng_torch"], b["rng_torch"])
    assert a["optimizer_updates"] == b["optimizer_updates"] == 4
    full_metrics = json.loads((full / "metrics.jsonl").read_text())
    resumed_metrics = json.loads((resumed / "metrics.jsonl").read_text())
    assert full_metrics == resumed_metrics
    assert full_metrics["training_sources"]["original_train"]["samples"] == 6
    assert full_metrics["training_sources"]["corrective_train"]["samples"] == 2
    assert set(full_metrics["validation_sources"]) == {"original_validation", "corrective_validation"}
    assert 550000 in a["reserved_test_scene_seeds"] and 700199 in a["reserved_test_scene_seeds"]
    assert 600000 in a["development_scene_seeds"]


def test_resume_rejects_changed_cache_and_existing_run(setup, tmp_path):
    arguments, _, paths = setup
    run = tmp_path / "run"
    training.main(arguments(run) + ["--stop-after-updates", "1"])
    with pytest.raises(ValueError, match="overwrite"):
        training.main(arguments(run))
    value = json.loads(paths[0].read_text())
    value["audit_sha256"] = "changed"
    paths[0].write_text(json.dumps(value))
    with pytest.raises(ValueError, match="Resume identity differs"):
        training.main(arguments(run) + ["--resume", str(run / "latest.pt")])


def test_memory_cap_refuses_before_resident_allocation(setup, tmp_path):
    arguments, _, _ = setup
    with pytest.raises(training.MemoryGuardError, match="ceiling"):
        training.main(arguments(tmp_path / "run") + ["--max-resident-gib", "0.000001"])
    assert not (tmp_path / "run").exists()


def test_mps_requirement_never_falls_back(monkeypatch):
    monkeypatch.setenv("PYTORCH_ENABLE_MPS_FALLBACK", "1")
    with pytest.raises(ValueError, match="fallback"):
        training.require_mps()
    monkeypatch.setenv("PYTORCH_ENABLE_MPS_FALLBACK", "0")
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: False)
    with pytest.raises(ValueError, match="Mac Studio"):
        training.require_mps()


def test_eval_only_weight_edit_cannot_resume(setup, tmp_path):
    arguments, _, _ = setup
    run = tmp_path / "run"
    run.mkdir()
    path = run / "edited.pt"
    torch.save({"resumable": False, "checkpoint_type": "evaluation-only-weight-edit"}, path)
    with pytest.raises(ValueError, match="Evaluation-only"):
        training.main(arguments(run) + ["--resume", str(path)])


def test_actual_temporal_trainer_checkpoint_passes_evaluator_contract(setup, tmp_path, monkeypatch):
    from drone_nav.temporal_model import TemporalWaypointPlanner, encoder_sha256, load_temporal_state
    from drone_nav.temporal_evaluate import validate_checkpoint
    from drone_nav.planner_evaluate import checkpoint_suite

    class CachedParent(nn.Module):
        def __init__(self):
            super().__init__()
            self.backbone = nn.Conv2d(3, 960, 1)
            self.pool = nn.AvgPool2d(4, 3)
            self.head = nn.Linear(3853, 9)
            self.register_buffer("image_mean", torch.zeros(1, 3, 1, 1))
            self.register_buffer("image_std", torch.ones(1, 3, 1, 1))
            self.register_buffer("state_scale", torch.ones(13))
            self.register_buffer("waypoint_scale", torch.tensor([2., 2., .5]).reshape(1, 1, 3))

    arguments, parent_path, paths = setup
    parent = CachedParent()
    checkpoint = torch.load(parent_path, weights_only=False)
    checkpoint["model"] = parent.state_dict()
    torch.save(checkpoint, parent_path)
    for path in paths:
        manifest = json.loads(path.read_text())
        manifest.update(parent_checkpoint_sha256=sha256(parent_path), encoder_sha256=encoder_sha256(parent))
        path.write_text(json.dumps(manifest))
    monkeypatch.setattr(training, "TemporalWaypointPlanner", lambda: TemporalWaypointPlanner(parent))
    monkeypatch.setattr(training, "load_temporal_state", load_temporal_state)
    run = tmp_path / "actual-model"
    assert training.main(arguments(run)) == 0
    saved = read(run)
    restored = TemporalWaypointPlanner(parent)
    load_temporal_state(restored, saved)
    assert checkpoint_suite(saved) == "diverse20-v1"
    result = validate_checkpoint(saved, SETTINGS, [700001], evaluation_role="held_out",
                                 expected_model_metadata=restored.parameter_metadata())
    assert result
    assert saved["update_evidence"]["frozen_unchanged"]
    assert saved["update_evidence"]["temporal_updated"]
    edited = deepcopy(saved)
    edited.update(checkpoint_type="evaluation-only-weight-edit", resumable=False,
                  weight_edit={"operation": "attenuate_residual"},
                  source_checkpoint_metadata=training.checkpoint_metadata(saved))
    edited["model"]["residual.weight"].mul_(.5)
    edited["model"]["residual.bias"].mul_(.5)
    edit_path = tmp_path / "actual-edited.pt"
    torch.save(edited, edit_path)
    ledger = tmp_path / "actual-evaluation-ledger.json"
    ledger.write_text(json.dumps({"development_scene_seeds": list(range(700000, 700040)),
                                 "test_selection_scene_seeds": list(range(700040, 700080))}))
    child = tmp_path / "actual-initialized"
    assert training.main(arguments(child) + ["--init-temporal-checkpoint", str(edit_path),
        "--evaluation-ledger", str(ledger), "--stop-after-updates", "1"]) == 2
    initialized = read(child)
    restored_child = TemporalWaypointPlanner(parent)
    load_temporal_state(restored_child, initialized)
    validate_checkpoint(initialized, SETTINGS, [700080], evaluation_role="held_out",
                        expected_model_metadata=restored_child.parameter_metadata())
    for seed in (700001, 700079):
        with pytest.raises(ValueError, match="overlap"):
            validate_checkpoint(initialized, SETTINGS, [seed], evaluation_role="held_out")


def test_environment_mismatch_is_rejected_before_training(setup, tmp_path):
    arguments, parent_path, _ = setup
    parent = torch.load(parent_path, weights_only=False)
    parent["environment_metadata"] = {**SETTINGS, "planner_hz": 99}
    torch.save(parent, parent_path)
    with pytest.raises(ValueError, match="environment metadata"):
        training.main(arguments(tmp_path / "bad-environment"))


def temporal_initialization(setup, tmp_path, *, edited=True):
    arguments, _, _ = setup
    source_run = tmp_path / "source-training"
    assert training.main(arguments(source_run)) == 0
    saved = read(source_run)
    # Deliberately poisonous runtime state must never be reused by weights-only init.
    saved.update(epoch=99, batch_offset=987, optimizer_updates=777,
                 rng_torch=torch.tensor([1], dtype=torch.uint8), rng_python="do not restore",
                 rng_numpy="do not restore")
    saved["model"]["residual.weight"].mul_(.5)
    saved["model"]["residual.bias"].mul_(.5)
    if edited:
        saved.update(checkpoint_type="evaluation-only-weight-edit", resumable=False,
                     weight_edit={"operation": "attenuate_residual", "source_checkpoint_sha256": "a" * 64},
                     source_checkpoint_metadata={"identity": {"source_identity": {"sources": [
                         {"test_selection_scene_seeds": [710006], "reserved_test_scene_seeds": [720000]}
                     ]}}, "development_scene_seeds": [710007]})
    saved["identity"]["source_identity"] = {"test_selection_scene_seeds": [710005]}
    path = tmp_path / "temporal-initialization.pt"
    torch.save(saved, path)
    return path, saved


@pytest.mark.parametrize("edited", [False, True])
def test_temporal_weights_only_init_has_fresh_optimizer_rng_and_counters(setup, tmp_path, monkeypatch, edited):
    arguments, parent_path, _ = setup
    initial_path, source = temporal_initialization(setup, tmp_path, edited=edited)
    original_hash, parent_hash = sha256(initial_path), sha256(parent_path)
    torch.manual_seed(17)
    expected_rng_model = TinyTemporal()
    expected_rng = torch.get_rng_state().clone()
    del expected_rng_model
    seen = []
    original_step = torch.optim.AdamW.step
    def inspect_first_step(optimizer, *args, **kwargs):
        assert not optimizer.state
        assert torch.equal(torch.get_rng_state(), expected_rng)
        actual = optimizer.param_groups[0]["params"]
        assert torch.equal(actual[0].detach(), source["model"]["residual.weight"])
        assert torch.equal(actual[1].detach(), source["model"]["residual.bias"])
        seen.append(True)
        return original_step(optimizer, *args, **kwargs)
    monkeypatch.setattr(torch.optim.AdamW, "step", inspect_first_step)
    run = tmp_path / "fresh-init"
    assert training.main(arguments(run) + ["--init-temporal-checkpoint", str(initial_path), "--stop-after-updates", "1"]) == 2
    saved = read(run)
    assert seen == [True]
    assert saved["epoch"] == 0 and saved["batch_offset"] == 2 and saved["optimizer_updates"] == 1
    assert all(state["step"].item() == 1 for state in saved["optimizer"]["state"].values())
    initialization = saved["identity"]["initialization"]
    assert initialization["checkpoint_sha256"] == original_hash
    metadata = initialization["source_checkpoint_metadata"]
    assert "optimizer" not in metadata and "rng_torch" not in metadata
    assert metadata["identity"]["source_identity"]["test_selection_scene_seeds"] == [710005]
    assert 710005 in saved["test_selection_scene_seeds"]
    if edited:
        assert metadata["weight_edit"] == source["weight_edit"]
        assert metadata["source_checkpoint_metadata"] == source["source_checkpoint_metadata"]
        assert 710006 in saved["test_selection_scene_seeds"] and 710007 in saved["development_scene_seeds"]
        assert 720000 in saved["reserved_test_scene_seeds"]
    assert sha256(initial_path) == original_hash and sha256(parent_path) == parent_hash
    assert saved["update_evidence"]["frozen_unchanged"]


def test_initialized_run_resumes_exactly_and_requires_unchanged_init_and_ledger(setup, tmp_path):
    arguments, _, _ = setup
    initial_path, _ = temporal_initialization(setup, tmp_path)
    ledger = tmp_path / "evaluation-ledger.json"
    ledger_content = {"development_scene_seeds": list(range(700000, 700040)),
                      "test_selection_scene_seeds": list(range(700040, 700080))}
    ledger.write_text(json.dumps(ledger_content))
    full, resumed = tmp_path / "full-init", tmp_path / "resumed-init"
    init_args = ["--init-temporal-checkpoint", str(initial_path), "--evaluation-ledger", str(ledger)]
    assert training.main(arguments(full) + init_args) == 0
    assert training.main(arguments(resumed) + init_args + ["--stop-after-updates", "1"]) == 2
    # Resume reopens immutable initializer and ledger automatically; no init flag.
    assert training.main(arguments(resumed) + ["--resume", str(resumed / "latest.pt")]) == 0
    a, b = read(full), read(resumed)
    assert a["identity"] == b["identity"]
    for name in a["model"]:
        assert torch.equal(a["model"][name], b["model"][name])
    assert a["identity"]["evaluation_ledger"]["content"] == ledger_content
    assert 700000 in a["development_scene_seeds"] and 700079 in a["test_selection_scene_seeds"]
    assert b["config"]["init_temporal_checkpoint_sha256"] == sha256(initial_path)
    assert b["config"]["evaluation_ledger_sha256"] == sha256(ledger)
    ledger.write_text(json.dumps({"development_scene_seeds": [700099]}))
    with pytest.raises(ValueError, match="Immutable.*changed"):
        training.main(arguments(resumed) + ["--resume", str(resumed / "latest.pt")])
    ledger.write_text(json.dumps(ledger_content))
    initial = torch.load(initial_path, weights_only=False)
    initial["extra_metadata"] = "changed"
    torch.save(initial, initial_path)
    with pytest.raises(ValueError, match="Immutable.*changed"):
        training.main(arguments(resumed) + ["--resume", str(resumed / "latest.pt")])


@pytest.mark.parametrize("change,message", [
    ("frozen_tensor", "frozen parent tensor differs"),
    ("parent_metadata", "model metadata differs"),
    ("environment", "environment metadata"),
    ("dtype", "dtype/shape"),
    ("contract", "requires a temporal-training"),
])
def test_temporal_initialization_rejects_incompatible_source(setup, tmp_path, change, message):
    arguments, _, _ = setup
    initial_path, source = temporal_initialization(setup, tmp_path)
    if change == "frozen_tensor":
        source["model"]["parent.weight"][0, 0] += 1
    elif change == "parent_metadata":
        source["model_metadata"]["parent_checkpoint_sha256"] = "f" * 64
    elif change == "environment":
        source["environment_metadata"] = {**SETTINGS, "planner_hz": 99}
    elif change == "dtype":
        source["model"]["residual.weight"] = source["model"]["residual.weight"].double()
    else:
        source["model_contract"] = training.PARENT_MODEL_CONTRACT
    torch.save(source, initial_path)
    run = tmp_path / "rejected"
    with pytest.raises(ValueError, match=message):
        training.main(arguments(run) + ["--init-temporal-checkpoint", str(initial_path)])
    assert not run.exists()


def test_recursive_initialization_selection_and_ledger_seeds_cannot_enter_cache(setup, tmp_path):
    arguments, _, _ = setup
    initial_path, source = temporal_initialization(setup, tmp_path)
    source["source_checkpoint_metadata"] = {"identity": {"source_identity": {"sources": [
        {"test_selection_scene_seeds": [100]}
    ]}}}
    torch.save(source, initial_path)
    with pytest.raises(ValueError, match="reserved evaluation/development seeds"):
        training.main(arguments(tmp_path / "ancestry-leak") + ["--init-temporal-checkpoint", str(initial_path)])
    ledger = tmp_path / "ledger.json"
    ledger.write_text(json.dumps({"development_scene_seeds": [101]}))
    with pytest.raises(ValueError, match="reserved evaluation/development seeds"):
        training.main(arguments(tmp_path / "ledger-leak") + ["--evaluation-ledger", str(ledger)])


@pytest.mark.parametrize("content", [
    {"unknown": []}, {"development_scene_seeds": [True]},
    {"test_selection_scene_seeds": [-1]}, {"development_scene_seeds": [1.5]},
])
def test_invalid_evaluation_ledgers_are_rejected(setup, tmp_path, content):
    arguments, _, _ = setup
    ledger = tmp_path / "ledger.json"
    ledger.write_text(json.dumps(content))
    with pytest.raises(ValueError, match="Evaluation ledger"):
        training.main(arguments(tmp_path / "bad-ledger") + ["--evaluation-ledger", str(ledger)])


def test_temporal_init_and_resume_are_mutually_exclusive(setup, tmp_path):
    arguments, _, _ = setup
    with pytest.raises(SystemExit):
        training.main(arguments(tmp_path / "run") + ["--resume", "resume.pt", "--init-temporal-checkpoint", "init.pt"])


def split_dataset(seeds):
    return SimpleNamespace(episodes=[{"seed": seed} for seed in seeds],
                           scene_ids={f"scene-{seed}" for seed in seeds})


@pytest.mark.parametrize("container", ["parent", "nested_edit"])
@pytest.mark.parametrize("alias,seed", [
    ("train_scene_seeds", 100), ("reserved_train_scene_seeds", 100), ("train_used_scene_seeds", 100),
    ("validation_scene_seeds", 200), ("reserved_validation_scene_seeds", 200),
    ("validation_used_scene_seeds", 200), ("eval_scene_seeds", 200),
])
def test_lineage_rejects_every_ancestral_opposite_split_alias(container, alias, seed):
    parent, initializer = {}, None
    if container == "parent":
        parent[alias] = [seed]
    else:
        initializer = {"source_checkpoint_metadata": {"identity": {"source_identity": {"sources": [
            {"source_checkpoint_metadata": {"lineage": {alias: [seed]}}}
        ]}}}}
    with pytest.raises(ValueError, match="ancestral opposite split"):
        training.lineage(parent, split_dataset([200]), split_dataset([100]), initialization=initializer)


def test_lineage_keeps_same_split_reuse_and_full_ancestral_reservations():
    initializer = {"source_checkpoint_metadata": {"identity": {"source_identity": {"sources": [
        {"train_used_scene_seeds": [300], "eval_scene_seeds": [400]}
    ]}}}}
    result = training.lineage({"train_scene_seeds": [100], "validation_scene_seeds": [200]},
                              split_dataset([100, 300]), split_dataset([200, 400]), initialization=initializer)
    assert result["reserved_train_scene_seeds"] == [100, 300]
    assert result["reserved_validation_scene_seeds"] == [200, 400]
    assert result["temporal_initialization"] == initializer


@pytest.mark.parametrize("alias,seed", [("reserved_validation_scene_seeds", 100), ("train_used_scene_seeds", 102)])
def test_weights_only_init_cannot_move_prior_scenes_across_splits(setup, tmp_path, alias, seed):
    arguments, _, _ = setup
    initial_path, source = temporal_initialization(setup, tmp_path)
    source["source_checkpoint_metadata"] = {"identity": {"source_identity": {"sources": [
        {"lineage": {alias: [seed]}}
    ]}}}
    torch.save(source, initial_path)
    run = tmp_path / "opposite-split-rejected"
    with pytest.raises(ValueError, match="ancestral opposite split"):
        training.main(arguments(run) + ["--init-temporal-checkpoint", str(initial_path)])
    assert not run.exists()
