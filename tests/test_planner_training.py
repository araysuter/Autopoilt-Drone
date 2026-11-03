"""Trainer recovery and safety checks using real mmap data and a tiny fake planner.

No torchvision model, network access, MPS device or simulator episode is needed.
"""
import hashlib
from contextlib import contextmanager
import json
from pathlib import Path
import random
import signal
import sys
import types
from unittest.mock import patch

import numpy as np
import pytest
import torch
from torch import nn

from drone_nav import planner_training as training


class TinyPlanner(nn.Module):
    bad_gradient = False
    observed = []
    initializations = []

    def __init__(self, *, pretrained=False, fine_tune_blocks=3):
        super().__init__()
        self.initializations.append(pretrained)
        self.backbone = nn.Sequential(nn.Linear(13, 4), nn.ReLU())
        self.head = nn.Sequential(nn.Dropout(.2), nn.Linear(4, 9))
        self.initialized_from = None
        self.phase = "head"
        if self.bad_gradient:
            self.head[1].weight.register_hook(lambda value: torch.full_like(value, float("nan")))

    def configure_phase(self, epoch, warmup_epochs=20):
        self.phase = "head" if epoch < warmup_epochs else "finetune"
        self.backbone.requires_grad_(self.phase == "finetune")
        self.head.requires_grad_(True)
        return self.phase

    def parameter_metadata(self):
        return {"trainable_parameters": sum(p.numel() for p in self.parameters() if p.requires_grad),
                "initialized_from": self.initialized_from, "phase": self.phase}

    def forward(self, images, states):
        self.observed.append((self.training, torch.is_grad_enabled()))
        return self.head(self.backbone(states)).reshape(-1, 3, 3)


@pytest.fixture
def setup(tmp_path, monkeypatch):
    from drone_nav.planner_data import CONTRACT_HASH, SCHEMA_VERSION
    from drone_nav.planner_sim import PLANNER_SETTINGS
    TinyPlanner.observed, TinyPlanner.initializations, TinyPlanner.bad_gradient = [], [], False
    module = types.ModuleType("drone_nav.planner_model")
    module.MobileNetWaypointPlanner = TinyPlanner
    def load(model, checkpoint):
        if checkpoint.get("model_contract") != training.MODEL_CONTRACT:
            raise ValueError("Incompatible planner model contract")
        model.load_state_dict(checkpoint["model"], strict=True)
    module.load_planner_state = load
    monkeypatch.setitem(sys.modules, "drone_nav.planner_model", module)
    monkeypatch.setattr(training, "source_identity", lambda: {"git_revision": "test-revision", "source_sha256": {}})

    def make(split, seed):
        directory = tmp_path / split
        directory.mkdir()
        rng = np.random.default_rng(seed)
        values = {"frames": np.zeros((4, 224, 224, 3), dtype=np.uint8),
                  "states": rng.normal(size=(4, 13)).astype(np.float32),
                  "targets": rng.uniform(-.1, .1, (4, 3, 3)).astype(np.float32),
                  "timestamps": np.arange(4, dtype=np.float64) / 10}
        for key, value in values.items():
            np.save(directory / f"{key}.npy", value)
        episode = {"seed": seed, "family": "grove", "scene_id": f"grove:{seed}", "n": 4,
                   **{key: f"{key}.npy" for key in values},
                   "hashes": {key: hashlib.sha256((directory / f"{key}.npy").read_bytes()).hexdigest() for key in values}}
        manifest = {"schema_version": SCHEMA_VERSION, "contract": training.MODEL_CONTRACT,
                    "split": split, "contract_hash": CONTRACT_HASH,
                    "environment_metadata": PLANNER_SETTINGS, "episodes": [episode], "n": 4}
        path = directory / "manifest.json"
        path.write_text(json.dumps(manifest))
        return path
    return make("train", 0), make("validation", 1000)


def arguments(setup, run):
    train, val = setup
    return ["--train-data", str(train), "--val-data", str(val), "--run-dir", str(run),
            "--epochs", "2", "--warmup-epochs", "1", "--batch-size", "2", "--threads", "1",
            "--max-seconds", "60", "--allow-local-smoke", "--allow-cpu-smoke", "--no-pretrained"]


def read(run):
    return torch.load(run / "latest.pt", weights_only=False)


@pytest.mark.parametrize("interrupt_step", [1, 3])
@pytest.mark.parametrize("precision", ["fp32", "bf16"])
def test_interrupted_resume_exactly_matches_two_phase_training(setup, tmp_path, interrupt_step, precision, monkeypatch):
    active = {"autocast": False, "entries": 0}
    @contextmanager
    def fake_autocast(*, device_type, dtype):
        assert device_type == "cpu" and dtype == torch.bfloat16
        active["autocast"], active["entries"] = True, active["entries"] + 1
        try:
            yield
        finally:
            active["autocast"] = False
    monkeypatch.setattr(torch, "autocast", fake_autocast)
    original_backward = torch.Tensor.backward
    def backward(tensor, *args, **kwargs):
        assert not active["autocast"]
        return original_backward(tensor, *args, **kwargs)
    monkeypatch.setattr(torch.Tensor, "backward", backward)
    original_mse = nn.functional.mse_loss
    def mse(prediction, target, *args, **kwargs):
        assert active["autocast"] == (precision == "bf16")
        assert prediction.dtype == target.dtype == torch.float32
        return original_mse(prediction, target, *args, **kwargs)
    monkeypatch.setattr(nn.functional, "mse_loss", mse)
    def argv(run):
        return arguments(setup, run) + ["--precision", precision]
    full, resumed = tmp_path / "full", tmp_path / "resumed"
    assert training.main(argv(full)) == 0
    original = torch.optim.AdamW.step
    steps = []
    def interrupt(optimizer, *args, **kwargs):
        result = original(optimizer, *args, **kwargs)
        steps.append(True)
        if len(steps) == interrupt_step:
            signal.raise_signal(signal.SIGTERM)
        return result
    with patch.object(torch.optim.AdamW, "step", interrupt):
        assert training.main(argv(resumed)) == 2
    interrupted = read(resumed)
    assert interrupted["epoch"] == interrupt_step // 2 and interrupted["batch_offset"] == 2
    assert json.loads((resumed / "experiment.json").read_text())["status"] == "interrupted"
    random.random(); np.random.random(); torch.rand(4)
    assert training.main(argv(resumed) + ["--resume", str(resumed / "latest.pt")]) == 0
    expected, actual = read(full), read(resumed)
    for name, value in expected["model"].items():
        assert torch.equal(value, actual["model"][name]), name
    for index, state in expected["optimizer"]["state"].items():
        for key, value in state.items():
            assert torch.equal(value, actual["optimizer"]["state"][index][key])
    assert torch.equal(expected["rng_torch"], actual["rng_torch"])
    assert expected["rng_python"] == actual["rng_python"]
    np.testing.assert_equal(expected["rng_numpy"], actual["rng_numpy"])
    assert [group["name"] for group in actual["optimizer"]["param_groups"]] == ["head", "backbone"]
    rows = [json.loads(line) for line in (resumed / "metrics.jsonl").read_text().splitlines()]
    assert [row["phase"] for row in rows] == ["head", "finetune"]
    assert rows[1]["trainable_parameters"] > rows[0]["trainable_parameters"]
    assert all(row["train_mse"] >= 0 and row["eval_mse"] >= 0 and row["samples_per_second"] > 0 for row in rows)
    assert (resumed / "best.pt").exists()
    status = json.loads((resumed / "experiment.json").read_text())
    assert status["status"] == "complete" and status["completed_epochs"] == 2
    assert json.loads((resumed / "heartbeat.json").read_text())["observed_at_utc"]
    assert actual["train_scene_seeds"] == [0] and actual["validation_scene_seeds"] == [1000]
    assert (False, False) in TinyPlanner.observed
    assert all(not gradients for train, gradients in TinyPlanner.observed if not train)
    assert not any(TinyPlanner.initializations)
    assert bool(active["entries"]) == (precision == "bf16")
    assert actual["precision"] == precision and actual["parameter_precision"] == "fp32"
    assert all(value.dtype == torch.float32 for value in actual["model"].values())
    if precision == "fp32":
        assert "precision" not in actual["identity"]
    else:
        assert actual["identity"]["precision"] == "bf16"
        with pytest.raises(ValueError, match="Resume identity differs"):
            training.main(arguments(setup, resumed) + ["--resume", str(resumed / "latest.pt")])


@pytest.mark.parametrize("change", ["seed", "source", "contract", "trainability", "data"])
def test_resume_guards(setup, tmp_path, monkeypatch, change):
    run = tmp_path / "run"
    training.main(arguments(setup, run))
    extra = []
    if change == "seed":
        extra = ["--seed", "18"]
    elif change == "source":
        monkeypatch.setattr(training, "source_identity", lambda: {"git_revision": "changed"})
    elif change in ("contract", "trainability"):
        checkpoint = read(run)
        if change == "contract":
            checkpoint["model_contract"] = "incompatible"
        else:
            checkpoint["trainable_parameters"] = []
        torch.save(checkpoint, run / "latest.pt")
    else:
        manifest = json.loads(setup[0].read_text())
        manifest["changed"] = True
        setup[0].write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="[Rr]esume|[Ii]ncompatible"):
        training.main(arguments(setup, run) + ["--resume", str(run / "latest.pt"), *extra])


def test_rejects_overlapping_seeds_and_wrong_family_coverage(setup):
    train, val = setup
    manifest = json.loads(val.read_text())
    manifest["episodes"][0].update(seed=0, scene_id="grove:0")
    val.write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="seed sets overlap"):
        training.validate_pair(train, val)
    manifest["episodes"][0].update(seed=1000, family="yard", scene_id="yard:1000")
    val.write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="family coverage differs"):
        training.validate_pair(train, val)


def test_nonfinite_gradient_fails_before_update_and_records_failure(setup, tmp_path):
    TinyPlanner.bad_gradient = True
    run = tmp_path / "bad-gradient"
    with patch.object(torch.optim.AdamW, "step") as step:
        with pytest.raises(RuntimeError, match="non-finite"):
            training.main(arguments(setup, run))
    step.assert_not_called()
    assert read(run)["batch_offset"] == 0
    assert json.loads((run / "experiment.json").read_text())["status"] == "failed"


def test_refuses_fresh_overwrite_and_cpu_fallback(setup, tmp_path, monkeypatch):
    run = tmp_path / "existing"
    run.mkdir()
    with pytest.raises(SystemExit):
        training.main(arguments(setup, run))
    monkeypatch.setenv("PYTORCH_ENABLE_MPS_FALLBACK", "1")
    with pytest.raises(SystemExit):
        training.main(arguments(setup, tmp_path / "fallback"))


def test_payload_checksum_change_rejected(setup, tmp_path):
    target = setup[0].parent / "targets.npy"
    values = np.load(target)
    values[0, 0, 0] += .01
    np.save(target, values)
    with pytest.raises(ValueError, match="checksum mismatch"):
        training.main(arguments(setup, tmp_path / "run"))


def healthy_memory():
    from drone_nav.memory_guard import GIB
    return {"physical_bytes": 64 * GIB, "nonreclaimable_bytes": 14 * GIB,
            "compressor_bytes": GIB, "swapouts": 42, "swap_used_bytes": GIB,
            "pressure_free_percent": 91, "process_rss_bytes": GIB, "process_peak_rss_bytes": GIB}


@pytest.mark.parametrize("mode", ["ram", "compressed-ram"])
def test_resident_batch_training_matches_mmap(setup, tmp_path, monkeypatch, mode):
    from drone_nav.memory_guard import MemoryGuard
    monkeypatch.setattr(training, "MemoryGuard", lambda **kwargs: MemoryGuard(snapshot_fn=healthy_memory, **kwargs))
    original, resident = tmp_path / "original", tmp_path / "resident"
    training.main(arguments(setup, original))
    assert training.main(arguments(setup, resident) + ["--data-residency", mode]) == 0
    expected, actual = read(original), read(resident)
    for key, value in expected["model"].items():
        assert torch.equal(value, actual["model"][key])
    assert actual["data_residency"]["mode"] == mode
    assert actual["data_residency"]["resident_bytes"] > 0
    assert actual["memory"]["baseline"]["swapouts"] == 42


def test_swap_growth_saves_post_update_cursor_before_stopping(setup, tmp_path, monkeypatch):
    from drone_nav.memory_guard import MemoryGuard
    sample = healthy_memory()
    monkeypatch.setattr(training, "MemoryGuard", lambda **kwargs: MemoryGuard(snapshot_fn=lambda: dict(sample), **kwargs))
    original = torch.optim.AdamW.step
    def swap_after_update(optimizer, *args, **kwargs):
        result = original(optimizer, *args, **kwargs)
        sample["swapouts"] += 1
        return result
    run = tmp_path / "memory-stop"
    with patch.object(torch.optim.AdamW, "step", swap_after_update):
        assert training.main(arguments(setup, run) + ["--data-residency", "ram", "--memory-check-seconds", "0.0000001"]) == 3
    checkpoint = read(run)
    assert checkpoint["epoch"] == 0 and checkpoint["batch_offset"] == 2
    assert checkpoint["optimizer"]["state"]
    status = json.loads((run / "experiment.json").read_text())
    assert status["status"] == "memory_guard"
    assert "swapouts increased" in status["error"]
    assert status["memory"]["latest"]["swapouts"] == 43


@pytest.mark.parametrize("mode", ["mmap", "ram", "compressed-ram"])
def test_explicit_expert_exclusion_audits_actual_counts_and_guards_resume(setup, tmp_path, monkeypatch, mode):
    from drone_nav.memory_guard import MemoryGuard
    monkeypatch.setattr(training, "MemoryGuard", lambda **kwargs: MemoryGuard(snapshot_fn=healthy_memory, **kwargs))
    original_manifests = []
    for path, failed_seed in zip(setup, (1, 1001)):
        manifest = json.loads(path.read_text())
        source = manifest["episodes"][0]
        source.update(collection_mode="expert", outcome={"success": True})
        failed = {**source, "seed": failed_seed, "scene_id": f"grove:{failed_seed}", "outcome": {"success": False}}
        corrective = {**source, "seed": failed_seed + 1, "scene_id": f"grove:{failed_seed + 1}",
                      "collection_mode": "corrective", "outcome": {"success": False}}
        manifest["episodes"].extend([failed, corrective])
        manifest["n"] *= 3
        path.write_text(json.dumps(manifest))
        original_manifests.append(path.read_bytes())
    run = tmp_path / "selected"
    argv = arguments(setup, run) + ["--data-residency", mode, "--exclude-failed-experts"]
    assert training.main(argv) == 0
    checkpoint = read(run)
    assert checkpoint["identity"]["exclude_failed_experts"] is True
    audit = checkpoint["identity"]["data_selection"]
    assert audit["train"]["source_episode_count"] == 3
    assert audit["train"]["selected_episode_count"] == 2
    assert audit["train"]["excluded_scene_ids"] == ["grove:1"]
    assert audit["validation"]["excluded_scene_ids"] == ["grove:1001"]
    assert checkpoint["train_used_scene_seeds"] == [0, 2]
    assert checkpoint["train_scene_seeds"] == [0, 1, 2]  # Entire source remains reserved against evaluation leakage.
    metadata = json.loads((run / "manifest.json").read_text())
    assert metadata["train_samples"] == metadata["eval_samples"] == 8
    assert metadata["train_episode_count"] == 2 and metadata["train_scenes"] == ["grove:0", "grove:2"]
    metrics = [json.loads(line) for line in (run / "metrics.jsonl").read_text().splitlines()]
    assert metrics[0]["data_selection"]["train"]["excluded_sample_count"] == 4
    assert checkpoint["data_residency"]["selection"] == audit
    assert all(path.read_bytes() == expected for path, expected in zip(setup, original_manifests))
    assert training.main(argv + ["--resume", str(run / "latest.pt")]) == 0
    unfiltered = [item for item in argv if item != "--exclude-failed-experts"]
    with pytest.raises(ValueError, match="Resume identity differs"):
        training.main(unfiltered + ["--resume", str(run / "latest.pt")])


def test_operational_epoch_stop_and_extended_time_resume_keep_identity_and_trajectory(setup, tmp_path):
    full, bounded = tmp_path / 'full', tmp_path / 'bounded'
    assert training.main(arguments(setup, full)) == 0
    assert training.main(arguments(setup, bounded) + ['--stop-after-epochs', '1', '--max-seconds', '30']) == 2
    stopped = read(bounded)
    assert stopped['epoch'] == 1 and stopped['batch_offset'] == 0
    assert stopped['identity']['epochs'] == 2
    assert 'stop_after_epochs' not in stopped['identity'] and 'max_seconds' not in stopped['identity']
    assert 'max_compressor_growth_gib' not in stopped['identity']
    status = json.loads((bounded / 'experiment.json').read_text())
    assert status['status'] == 'epoch_budget' and status['requested_epochs'] == 2
    assert training.main(arguments(setup, bounded) + ['--resume', str(bounded / 'latest.pt')]) == 0
    final = read(bounded)
    assert final['identity'] == stopped['identity']
    assert final['cumulative_wall_seconds'] >= stopped['cumulative_wall_seconds']
    assert final['optimizer_updates'] == 4
    for key, value in read(full)['model'].items():
        assert torch.equal(value, final['model'][key])
    diagnostics = [json.loads(line) for line in (bounded / 'memory-diagnostics.jsonl').read_text().splitlines()]
    stages = {row['stage'] for row in diagnostics}
    assert {'after_cache_load', 'first_forward', 'first_backward', 'after_update',
            'epoch_start', 'validation_start', 'validation_end', 'epoch_end'} <= stages
    assert [row['optimizer_updates'] for row in diagnostics if row['stage'] == 'after_update'] == [1, 2, 3, 4]


def test_compressor_policy_and_original_baseline_restore_before_cache(setup, tmp_path, monkeypatch):
    from drone_nav.memory_guard import GIB, MemoryGuard, MemoryGuardError
    from drone_nav import planner_data
    sample = healthy_memory()
    baseline = dict(sample)
    created = []
    def guard(**kwargs):
        value = MemoryGuard(snapshot_fn=lambda: dict(sample), **kwargs)
        created.append(value)
        return value
    monkeypatch.setattr(training, 'MemoryGuard', guard)
    original_step = torch.optim.AdamW.step
    def compress(optimizer, *args, **kwargs):
        result = original_step(optimizer, *args, **kwargs)
        sample['compressor_bytes'] = 9 * GIB
        return result
    run = tmp_path / 'calibrated'
    argv = arguments(setup, run) + ['--data-residency', 'ram', '--max-compressor-growth-gib', '12']
    with patch.object(torch.optim.AdamW, 'step', compress):
        assert training.main(argv + ['--stop-after-epochs', '1']) == 2
    checkpoint = read(run)
    assert checkpoint['identity']['max_compressor_growth_gib'] == 12
    assert checkpoint['memory']['baseline'] == baseline
    assert training.main(argv + ['--resume', str(run / 'latest.pt')]) == 0
    assert created[-1].baseline == baseline and created[-1].baseline_restored
    assert read(run)['memory']['baseline'] == baseline
    with pytest.raises(ValueError, match='Resume identity differs'):
        training.main(argv + ['--resume', str(run / 'latest.pt'), '--max-compressor-growth-gib', '13'])
    sample['compressor_bytes'] = 14 * GIB
    def forbidden_cache(*args, **kwargs):
        pytest.fail('Cache loading started before restored baseline check')
    monkeypatch.setattr(planner_data, 'ResidentPlannerDataset', forbidden_cache)
    with pytest.raises(MemoryGuardError, match='compressor growth'):
        training.main(argv + ['--resume', str(run / 'latest.pt')])


@pytest.mark.parametrize('extra', [
    ['--max-compressor-growth-gib', '0'], ['--max-compressor-growth-gib', '17'],
    ['--max-compressor-growth-gib', 'nan'], ['--max-compressor-growth-gib', 'inf'],
    ['--stop-after-epochs', '0'], ['--stop-after-epochs', '3'],
])
def test_calibration_cli_rejects_invalid_limits(setup, tmp_path, extra):
    with pytest.raises(SystemExit):
        training.main(arguments(setup, tmp_path / 'invalid') + extra)


def test_periodic_memory_diagnostics_trace_plateau_without_per_batch_records(setup, tmp_path, monkeypatch):
    train_manifest = json.loads(setup[0].read_text())
    source = train_manifest['episodes'][0]
    train_manifest['episodes'] = [{**source, 'seed': seed, 'scene_id': f'grove:{seed}'} for seed in range(8)]
    train_manifest['n'] = 32
    setup[0].write_text(json.dumps(train_manifest))
    clock = {'now': 0., 'updates': 0}
    monkeypatch.setattr(training.time, 'monotonic', lambda: clock['now'])
    original_step = torch.optim.AdamW.step
    def step(optimizer, *args, **kwargs):
        result = original_step(optimizer, *args, **kwargs)
        clock['updates'] += 1
        if clock['updates'] > 20:
            clock['now'] += 3
        return result
    monkeypatch.setattr(torch.optim.AdamW, 'step', step)
    original_forward = TinyPlanner.forward
    def forward(model, *args, **kwargs):
        result = original_forward(model, *args, **kwargs)
        if not model.training:
            clock['now'] += 7.5
        return result
    monkeypatch.setattr(TinyPlanner, 'forward', forward)
    run = tmp_path / 'periodic-diagnostics'
    assert training.main(arguments(setup, run) + ['--epochs', '1', '--batch-size', '1']) == 0
    rows = [json.loads(line) for line in (run / 'memory-diagnostics.jsonl').read_text().splitlines()]
    assert len([row for row in rows if row['stage'] == 'after_update']) == 20
    intervals = [row for row in rows if row['stage'] == 'training_interval']
    assert [row['optimizer_updates'] for row in intervals] == [30]
    assert len([row for row in rows if row['stage'] == 'validation_interval']) == 1
