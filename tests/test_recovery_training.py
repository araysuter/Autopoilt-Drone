"""Recovery objective, quality gates, compact lineage and exact trainer recovery.

The orchestration test explicitly substitutes CPU/model/cache doubles. Actual
MPS execution remains a separate Studio acceptance check.
"""
from copy import deepcopy
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from torch import nn

from drone_nav import recovery_training as training
from drone_nav.action_temporal_model import model_contract
from drone_nav.planner_sim import planner_settings


SETTINGS = planner_settings("diverse20-v1")
SETTINGS_HASH = training.hashlib.sha256(json.dumps(SETTINGS, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
TEACHER = {"teacher_contract": "verified-new-teacher", "teacher_source_sha256": "a" * 64,
           "simulator_source_hashes": {name: "b" * 64 for name in ("planner_sim.py", "scenes.py", "scene_suite.py", "outdoor_env.py")}}


class TinyRecovery(nn.Module):
    def __init__(self, *, context_length=128):
        super().__init__()
        self.context_length = context_length
        self.model_contract = model_contract(context_length)
        self.parent = nn.Linear(2, 9)
        self.parent.requires_grad_(False)
        self.residual = nn.Linear(3, 9)
        nn.init.zeros_(self.residual.weight)
        nn.init.zeros_(self.residual.bias)
        self.parent_hash = None

    def load_parent(self, saved, *, checkpoint_sha256):
        self.parent.load_state_dict(saved["model"])
        self.parent_hash = checkpoint_sha256

    def parameter_metadata(self):
        return {"model_contract": self.model_contract, "context_length": self.context_length,
                "encoder_sha256": "test-encoder", "parent_checkpoint_sha256": self.parent_hash}

    def forward_components(self, features, states, actions, lengths):
        rows = torch.arange(len(lengths))
        current = features[rows, lengths - 1, :2]
        previous_available = actions[rows, lengths - 1, -1:]
        parent = self.parent(current).reshape(-1, 3, 3)
        residual = self.residual(torch.cat((current, previous_available), dim=1)).reshape(-1, 3, 3)
        return {"prediction": parent + residual, "parent_prediction": parent, "logit_residual": residual}


class Guard:
    def __init__(self, **kwargs):
        self.baseline = kwargs.get("baseline") or {"swapouts": 0}
        self.latest = dict(self.baseline)

    def check(self, **kwargs):
        return self.latest

    def preflight(self, *args, **kwargs):
        return 64 * training.GIB

    def report(self):
        return {"baseline": self.baseline, "latest": self.latest}


class Dataset:
    def __init__(self, paths, *, split, context_length, **kwargs):
        self.context_length, self.split = context_length, split
        self.cache_manifests = [json.loads(Path(p).read_text()) for p in paths]
        self.source_names = [m["source_name"] for m in self.cache_manifests]
        self.episodes = [{"seed": seed} for seed in ((100, 800000) if split == "train" else (200, 900000))]
        self.scene_ids = {f"scene-{e['seed']}" for e in self.episodes}
        self.resident_bytes = 1024

    def __len__(self):
        return 8

    def source_labels(self, indices):
        return ["anchor" if i < 4 else "dagger" for i in indices]

    def epoch_order(self, seed, *, source_weights, episode_balanced, focus_fraction):
        assert source_weights == {"anchor": .5, "dagger": .5}
        assert episode_balanced and focus_fraction == .5
        return np.random.default_rng(seed).permutation(8)

    def batch(self, indices):
        features = np.zeros((len(indices), self.context_length, 3840), np.float32)
        states = np.zeros((len(indices), self.context_length, 13), np.float32)
        actions = np.zeros((len(indices), self.context_length, 9), np.float32)
        targets = np.full((len(indices), 3, 3), .2, np.float32)
        for row, i in enumerate(indices):
            features[row, 0, :2] = [i / 10, 1 - i / 10]
            if i < 4:
                targets[row] = np.nan  # This old teacher must not supervise anchors.
            else:
                actions[row, 0, -1] = 1
        return features, states, actions, np.ones(len(indices), np.int64), targets


@pytest.fixture
def setup(tmp_path, monkeypatch):
    monkeypatch.setattr(training, "require_mps", lambda: torch.device("cpu"))
    monkeypatch.setattr(training, "MemoryGuard", Guard)
    monkeypatch.setattr(training, "ActionTemporalWaypointPlanner", TinyRecovery)
    monkeypatch.setattr(training, "load_action_temporal_state", lambda model, saved: model.load_state_dict(saved["model"]))
    monkeypatch.setattr(training, "source_identity", lambda: {"git_revision": "test", "source_sha256": {"recovery": "fixed"}})
    monkeypatch.setattr(training, "teacher_source_identity", lambda: TEACHER)
    parent = tmp_path / "parent.pt"
    torch.manual_seed(5)
    torch.save({"model_contract": training.PARENT_MODEL_CONTRACT, "model": TinyRecovery().parent.state_dict(),
                "environment_metadata": SETTINGS, "contract_hash": SETTINGS_HASH,
                "train_scene_seeds": [100], "validation_scene_seeds": [200], "reserved_test_scene_seeds": [500000]}, parent)
    quality = tmp_path / "teacher-quality.json"
    report = {"schema": "recovery-teacher-quality-v1", "status": "complete", **TEACHER,
              "cases": [{"case_id": "prefix", "kind": "actual_failure_prefix", "result": {"complete": True}}],
              "gate": {"accepted": True, "required_case_ids": ["prefix"]}}
    quality.write_text(json.dumps(report))
    ledger = tmp_path / "evaluation-ledger.json"
    ledger.write_text(json.dumps({"development_scene_seeds": list(range(650000, 650040)),
                                  "test_selection_scene_seeds": list(range(700000, 700120)),
                                  "reserved_test_scene_seeds": list(range(700120, 700200))}))
    paths = []
    for split in ("train", "validation"):
        for source in ("anchor", "dagger"):
            path = tmp_path / f"{split}-{source}.json"
            manifest = {"source_name": source, "source_environment_metadata": SETTINGS, "source_contract_hash": SETTINGS_HASH,
                        "parent_checkpoint_sha256": training.file_sha256(parent), "encoder_sha256": "test-encoder"}
            if source == "dagger":
                manifest.update(teacher_quality_report_sha256=training.file_sha256(quality),
                                teacher_contract=TEACHER["teacher_contract"], teacher_source_sha256=TEACHER["teacher_source_sha256"])
            path.write_text(json.dumps(manifest))
            paths.append(path)
    module = SimpleNamespace(RecoverySequenceDataset=Dataset, estimate_recovery_cache_bytes=lambda paths: 1024,
        validate_recovery_cache_splits=lambda train, val: ([json.loads(p.read_text()) for p in train], [json.loads(p.read_text()) for p in val]))
    monkeypatch.setitem(sys.modules, "drone_nav.recovery_features", module)
    def arguments(run):
        return ["--parent-checkpoint", str(parent), "--train-cache", str(paths[0]), "--train-cache", str(paths[1]),
                "--val-cache", str(paths[2]), "--val-cache", str(paths[3]), "--teacher-quality-report", str(quality),
                "--evaluation-ledger", str(ledger), "--run-dir", str(run), "--epochs", "2", "--stop-after-epochs", "2",
                "--batch-size", "2", "--threads", "1", "--allow-local-smoke"]
    return arguments, parent, quality, ledger, paths


def read(run):
    return torch.load(run / "latest.pt", map_location="cpu", weights_only=False)


def test_original_anchor_ignores_old_targets_and_penalty_applies_only_to_dagger():
    model = TinyRecovery()
    with torch.no_grad():
        model.residual.bias.fill_(.3)
    batch = tuple(torch.from_numpy(a) for a in Dataset([], split="train", context_length=128).batch([0, 4]))
    loss, rows = training.objective(model, batch, ["anchor", "dagger"], residual_penalty=.1)
    assert torch.isfinite(loss)
    assert rows[0, 0].item() == pytest.approx(.09)
    assert rows[0, 0].item() == rows[0, 1].item()  # Anchor receives no logit penalty.
    assert rows[1, 0].item() - rows[1, 1].item() == pytest.approx(.009)
    loss.backward()
    assert model.residual.bias.grad is not None and torch.isfinite(model.residual.bias.grad).all()
    assert all(p.grad is None for p in model.parent.parameters())


def test_interrupted_recovery_resume_exactly_matches_uninterrupted(setup, tmp_path):
    arguments, parent, _, _, _ = setup
    parent_hash = training.file_sha256(parent)
    full, resumed = tmp_path / "full", tmp_path / "resumed"
    assert training.main(arguments(full)) == 0
    assert training.main(arguments(resumed) + ["--stop-after-updates", "2"]) == 2
    partial = read(resumed)
    assert partial["epoch"] == 0 and partial["batch_offset"] == 4
    assert partial["update_evidence"]["frozen_unchanged"] and partial["update_evidence"]["temporal_updated"]
    assert training.main(arguments(resumed) + ["--resume", str(resumed / "latest.pt")]) == 0
    a, b = read(full), read(resumed)
    for name in a["model"]:
        assert torch.equal(a["model"][name], b["model"][name]), name
    for index, state in a["optimizer"]["state"].items():
        for name, value in state.items():
            assert torch.equal(value, b["optimizer"]["state"][index][name])
    assert torch.equal(a["rng_torch"], b["rng_torch"])
    assert a["identity"] == b["identity"]
    assert a["optimizer_updates"] == b["optimizer_updates"] == 8
    assert training.file_sha256(parent) == parent_hash
    assert (full / "metrics.jsonl").read_text() == (resumed / "metrics.jsonl").read_text()
    metrics = json.loads((full / "metrics.jsonl").read_text().splitlines()[0])
    assert metrics["validation_source_weights"] == {"anchor": .5, "dagger": .5}
    assert set(metrics["validation_sources"]) == {"anchor", "dagger"}
    assert a["model_contract"] == model_contract(128)
    assert a["train_scene_seeds"] == [100, 800000]
    assert a["validation_scene_seeds"] == [200, 900000]
    assert len(a["test_selection_scene_seeds"]) == 120
    assert set(range(700120, 700200)) <= set(a["reserved_test_scene_seeds"])
    assert not set(range(700120, 700200)) & set(a["test_selection_scene_seeds"])
    assert "parent_provenance" not in a and len(json.dumps(a["identity"])) < 10000


def test_epoch_stage_stop_is_resumable_without_changing_fifty_epoch_ceiling(setup, tmp_path):
    arguments, _, _, _, _ = setup
    run = tmp_path / "staged"
    assert training.main(arguments(run) + ["--epochs", "50", "--stop-after-epochs", "1"]) == 2
    assert read(run)["epoch"] == 1 and read(run)["identity"]["epochs"] == 50
    assert training.main(arguments(run) + ["--epochs", "50", "--stop-after-epochs", "2", "--resume", str(run / "latest.pt")]) == 2
    assert read(run)["epoch"] == 2


@pytest.mark.parametrize("change,message", [("rejected", "explicitly accepted"), ("source", "source/contract"),
    ("prefix", "actual-failure-prefix"), ("cache_teacher", "teacher provenance"), ("ledger", "consumed tests")])
def test_quality_and_consumed_evaluation_gates(setup, tmp_path, change, message):
    arguments, _, quality, ledger, paths = setup
    if change == "ledger":
        ledger.write_text(json.dumps({"test_selection_scene_seeds": [700000]}))
    elif change == "cache_teacher":
        cache = json.loads(paths[1].read_text())
        cache["teacher_source_sha256"] = "wrong-teacher"
        paths[1].write_text(json.dumps(cache))
    else:
        report = json.loads(quality.read_text())
        if change == "rejected":
            report["gate"]["accepted"] = False
        elif change == "source":
            report["teacher_source_sha256"] = "wrong-source"
        else:
            report["cases"][0]["kind"] = "initial"
        quality.write_text(json.dumps(report))
    with pytest.raises(ValueError, match=message):
        training.main(arguments(tmp_path / "rejected"))
    assert not (tmp_path / "rejected").exists()


def test_resume_rejects_changed_cache_and_eval_only_checkpoint(setup, tmp_path):
    arguments, _, _, _, paths = setup
    run = tmp_path / "run"
    training.main(arguments(run) + ["--stop-after-updates", "1"])
    value = json.loads(paths[0].read_text())
    value["extra"] = "changed"
    paths[0].write_text(json.dumps(value))
    with pytest.raises(ValueError, match="resume identity differs"):
        training.main(arguments(run) + ["--resume", str(run / "latest.pt")])
    edited = run / "edited.pt"
    torch.save({"checkpoint_type": "evaluation-only-weight-edit", "resumable": False}, edited)
    with pytest.raises(ValueError, match="Only unedited"):
        training.main(arguments(run) + ["--resume", str(edited)])


def test_recovery_memory_cap_fails_before_resident_loading(setup, tmp_path):
    arguments, _, _, _, _ = setup
    with pytest.raises(training.MemoryGuardError, match="RAM ceiling"):
        training.main(arguments(tmp_path / "too-large") + ["--max-resident-gib", "0.0000001"])


def test_recovery_ceiling_and_review_stage_are_enforced(setup, tmp_path, monkeypatch):
    arguments, _, _, _, _ = setup
    with pytest.raises(SystemExit):
        training.main(arguments(tmp_path / "over-ceiling") + ["--epochs", "51"])
    monkeypatch.setattr(training, "mounted_nas", lambda _: tmp_path / "nas")
    nas_args = [arg for arg in arguments(tmp_path / "skipped-review") if arg != "--allow-local-smoke"]
    with pytest.raises(ValueError, match="five additional epochs"):
        training.main(nas_args + ["--nas-root", str(tmp_path / "nas"), "--epochs", "50", "--stop-after-epochs", "10"])


def test_fresh_reserved_tests_cannot_enter_training_and_are_not_marked_consumed(setup, tmp_path):
    arguments, _, _, ledger, _ = setup
    content = json.loads(ledger.read_text())
    content["reserved_test_scene_seeds"] += [800000]
    ledger.write_text(json.dumps(content))
    with pytest.raises(ValueError, match="reserved/consumed evaluation"):
        training.main(arguments(tmp_path / "reserved-train-rejected"))
    content["reserved_test_scene_seeds"] = [700119]
    ledger.write_text(json.dumps(content))
    with pytest.raises(ValueError, match="separate from consumed"):
        training.load_evaluation_ledger(ledger)


def gate002_report(quality):
    prior = quality.with_name("quality-001-rejected.json")
    prior.write_text(json.dumps({"gate": {"accepted": False}}))
    cases = [{"case_id": f"positive-{i}", "kind": "actual_failure_prefix" if i >= 40 else "initial",
              "result": {"complete": True, "success": True, "collision": False, "out_of_bounds": False}}
             for i in range(51)]
    negatives = [{"case_id": f"negative-{i}", "kind": "unsafe_origin_negative", "expected_invalid": True, "passed": True,
                  "result": {"planner_inferences": 1, "stop_reason": "unsafe_origin", "initial_routecost_m": None,
                             "complete": False, "success": False, "collision": False, "out_of_bounds": False}}
                 for i in range(2)]
    return {"schema": "recovery-teacher-quality-v1", "status": "complete", **TEACHER,
            "gate_profile": "bounded-safe-prefix-recovery-plus-unsafe-rejection-v1",
            "cases": cases, "negative_cases": negatives,
            "prior_report": {"path": str(prior), "sha256": training.file_sha256(prior), "gate_accepted": False,
                             "preserved_unchanged": True},
            "gate": {"accepted": True, "required_case_ids": [c["case_id"] for c in cases],
                     "required_negative_case_ids": [c["case_id"] for c in negatives],
                     "positive_required_cases": 51, "positive_successful_cases": 51,
                     "negative_required_cases": 2, "negative_passed_cases": 2}}


@pytest.mark.parametrize("change,message", [(None, None), ("positive", "positive/negative"),
    ("negative", "reject immediately"), ("count", "positive/negative"), ("prior", "Immutable.*changed")])
def test_gate002_separates_fifty_one_recoveries_and_two_correct_negative_controls(setup, tmp_path, change, message):
    _, _, quality, _, paths = setup
    report = gate002_report(quality)
    if change == "positive":
        report["cases"][0]["result"]["success"] = False
    elif change == "negative":
        report["negative_cases"][0]["result"]["planner_inferences"] = 2
    elif change == "count":
        report["gate"]["negative_passed_cases"] = 1
    elif change == "prior":
        Path(report["prior_report"]["path"]).write_text(json.dumps({"gate": {"accepted": True}}))
    quality.write_text(json.dumps(report))
    digest = training.file_sha256(quality)
    manifests = [json.loads(p.read_text()) for p in paths]
    for manifest in manifests:
        if manifest["source_name"] == "dagger":
            manifest["teacher_quality_report_sha256"] = digest
    if message:
        with pytest.raises(ValueError, match=message):
            training.verify_teacher_quality(report, manifests, digest)
    else:
        accepted = training.verify_teacher_quality(report, manifests, digest)
        assert accepted["positive_required_cases"] == 51 and accepted["negative_required_cases"] == 2


def test_compact_ancestral_split_reservations_are_recursive_and_enforced():
    parent = {"source_checkpoint_metadata": {"identity": {"sources": [
        {"reserved_train_scene_seeds": [100]}, {"eval_scene_seeds": [200]}
    ]}}, "unused_large_metadata": "x" * 1000000}
    train = SimpleNamespace(episodes=[{"seed": 200}], scene_ids={"a"})
    val = SimpleNamespace(episodes=[{"seed": 300}], scene_ids={"b"})
    with pytest.raises(ValueError, match="ancestral"):
        training.split_provenance(parent, train, val, {})
    train.episodes[0]["seed"], val.episodes[0]["seed"] = 300, 100
    with pytest.raises(ValueError, match="ancestral"):
        training.split_provenance(parent, train, val, {})
    train.episodes[0]["seed"], val.episodes[0]["seed"] = 100, 200
    result = training.split_provenance(parent, train, val, {})
    assert result["train_scene_seeds"] == [100] and result["validation_scene_seeds"] == [200]
    assert len(json.dumps(result)) < 10000
    train.episodes[0]["seed"] = 700119
    with pytest.raises(ValueError, match="evaluation seeds"):
        training.split_provenance(parent, train, val, {})


def test_real_recovery_cache_model_and_trainer_integrate_without_encoder_calls(tmp_path, monkeypatch):
    import test_recovery_features as fixtures
    from test_temporal_model import FakeParent
    from drone_nav.action_temporal_model import ActionTemporalWaypointPlanner, encoder_sha256, load_action_temporal_state
    from drone_nav.recovery_features import sha256

    torch.set_num_threads(1)
    parent_model = FakeParent()
    monkeypatch.setattr(fixtures, "ENVIRONMENT", SETTINGS)
    monkeypatch.setattr(fixtures, "ENCODER", encoder_sha256(parent_model))
    raw_train, parent, quality = fixtures.raw_source(tmp_path / "dagger-train", lengths=(5,), base_seed=800000)
    raw_val, _, _ = fixtures.raw_source(tmp_path / "dagger-val", split="validation", lengths=(5,), base_seed=900000)
    torch.save({"model_contract": training.PARENT_MODEL_CONTRACT, "model": parent_model.state_dict(),
                "environment_metadata": SETTINGS, "contract_hash": SETTINGS_HASH,
                "train_scene_seeds": [100], "validation_scene_seeds": [200]}, parent)
    teacher = {"teacher_contract": "teacher-v1", "teacher_source_sha256": fixtures.TEACHER_SHA,
               "simulator_source_hashes": TEACHER["simulator_source_hashes"]}
    quality.write_text(json.dumps({"schema": "recovery-teacher-quality-v1", "status": "complete", **teacher,
        "gate": {"accepted": True, "required_case_ids": ["prefix"]},
        "cases": [{"case_id": "prefix", "kind": "actual_failure_prefix", "result": {"complete": True}}]}))
    for path in (raw_train, raw_val):
        manifest = json.loads(path.read_text())
        manifest["teacher_quality_report_sha256"] = sha256(quality)
        path.write_text(json.dumps(manifest))
    dagger_train = fixtures.build(raw_train, parent, quality, tmp_path / "dagger-train-cache")
    dagger_val = fixtures.build(raw_val, parent, quality, tmp_path / "dagger-val-cache")
    anchor_train = fixtures.anchor(tmp_path / "anchor-train", parent, split="train", seed=100)
    anchor_val = fixtures.anchor(tmp_path / "anchor-val", parent, split="validation", seed=200)
    ledger = tmp_path / "ledger.json"
    ledger.write_text(json.dumps({"test_selection_scene_seeds": list(range(700000, 700120)),
                                 "reserved_test_scene_seeds": list(range(700120, 700200))}))
    monkeypatch.setattr(training, "require_mps", lambda: torch.device("cpu"))
    monkeypatch.setattr(training, "MemoryGuard", Guard)
    monkeypatch.setattr(training, "teacher_source_identity", lambda: teacher)
    monkeypatch.setattr(training, "source_identity", lambda: {"git_revision": "test", "source_sha256": {}})
    encoder_calls = []
    def make_model(*, context_length):
        model = ActionTemporalWaypointPlanner(context_length=context_length, parent=parent_model)
        model.parent.backbone.register_forward_hook(lambda *args: encoder_calls.append(True))
        return model
    monkeypatch.setattr(training, "ActionTemporalWaypointPlanner", make_model)
    run = tmp_path / "integrated"
    assert training.main(["--parent-checkpoint", str(parent), "--train-cache", str(anchor_train),
        "--train-cache", str(dagger_train), "--val-cache", str(anchor_val), "--val-cache", str(dagger_val),
        "--teacher-quality-report", str(quality), "--evaluation-ledger", str(ledger), "--run-dir", str(run),
        "--epochs", "1", "--stop-after-epochs", "1", "--batch-size", "2", "--threads", "1", "--allow-local-smoke"]) == 0
    saved = read(run)
    restored = ActionTemporalWaypointPlanner(context_length=128, parent=parent_model)
    load_action_temporal_state(restored, saved)
    assert not encoder_calls
    assert saved["update_evidence"]["frozen_unchanged"] and saved["update_evidence"]["temporal_updated"]
    assert saved["model_metadata"] == restored.parameter_metadata()
    assert saved["reserved_test_scene_seeds"] == list(range(700120, 700200))
    assert not set(saved["reserved_test_scene_seeds"]) & set(saved["test_selection_scene_seeds"])
    for name, value in parent_model.state_dict().items():
        assert torch.equal(saved["model"]["parent." + name], value)
