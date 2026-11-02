"""Benchmark selection uses complete measured throughput, including the 20/80 phase mix."""
import importlib.util
import json
from pathlib import Path
import sys
import types

import pytest


spec = importlib.util.spec_from_file_location("planner_benchmark_script", Path(__file__).parents[1] / "scripts" / "benchmark-planner.py")
benchmark = importlib.util.module_from_spec(spec)
spec.loader.exec_module(benchmark)


def row(batch, phase, rate, status="complete"):
    return {"batch_size": batch, "phase": phase, "samples_per_second": rate, "status": status}


def test_recommends_highest_workload_throughput_instead_of_largest_batch():
    rows = [row(128, "head", 400), row(128, "finetune", 200),
            row(256, "head", 500), row(256, "finetune", 180),
            row(512, "head", 1000), row(512, "finetune", 1000, "partial")]
    recommendation = benchmark.throughput_recommendation(rows, ["head", "finetune"])
    assert recommendation["selection"]["batch_size"] == 128
    assert recommendation["selection"]["effective_samples_per_second"] == pytest.approx(1 / (.2 / 400 + .8 / 200))
    assert len(recommendation["candidates"]) == 2


def test_no_safe_complete_phase_pair_has_no_recommendation():
    assert benchmark.throughput_recommendation([row(128, "head", 100)], ["head", "finetune"])["selection"] is None


def test_benchmark_rejects_ambiguous_or_unbounded_inputs_before_gpu():
    with pytest.raises(SystemExit):
        benchmark.main(["--batches", "512", "128"])
    with pytest.raises(SystemExit):
        benchmark.main(["--train-data", "only-train.json"])


def test_resident_allocation_failure_still_writes_memory_stop_report(tmp_path, monkeypatch):
    import torch
    from drone_nav import memory_guard, planner_data, planner_training
    module = types.ModuleType("drone_nav.planner_model")
    module.MODEL_CONTRACT = planner_training.MODEL_CONTRACT
    module.MobileNetWaypointPlanner = object
    monkeypatch.setitem(sys.modules, "drone_nav.planner_model", module)
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: True)
    monkeypatch.delenv("PYTORCH_ENABLE_MPS_FALLBACK", raising=False)
    class Guard:
        def preflight(self, *args, **kwargs):
            return 10 * memory_guard.GIB
        def report(self):
            return {"baseline": {"swapouts": 42}}
    monkeypatch.setattr(memory_guard, "MemoryGuard", lambda **kwargs: Guard())
    monkeypatch.setattr(planner_training, "validate_pair", lambda *args: ({}, {}))
    monkeypatch.setattr(planner_data, "estimate_resident_bytes", lambda manifest: 1)
    def exhausted(*args, **kwargs):
        raise MemoryError("combined resident budget exhausted")
    monkeypatch.setattr(planner_data, "ResidentPlannerDataset", exhausted)
    report = tmp_path / "memory-stop.json"
    assert benchmark.main(["--train-data", "train.json", "--val-data", "val.json", "--data-residency", "ram",
                           "--output", str(report), "--batches", "128", "--max-seconds", "1"]) == 3
    result = json.loads(report.read_text())
    assert result["stop_reason"] == "memory_guard"
    assert "budget exhausted" in result["results"][0]["error"]
    assert result["throughput_recommendation"]["selection"] is None
