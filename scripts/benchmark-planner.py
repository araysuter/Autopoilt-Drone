#!/usr/bin/env python3
"""Bounded FP32 planner benchmark with optional actual resident data; no downloads."""
from __future__ import annotations

import argparse
import gc
import json
import math
import os
from pathlib import Path
import platform
import signal
import statistics
import sys
from time import perf_counter

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def throughput_recommendation(results, phases):
    """Compare the requested 20/80 epoch workload, without changing training settings."""
    candidates = []
    for batch in sorted({row["batch_size"] for row in results if "batch_size" in row}):
        rows = {row["phase"]: row for row in results if row.get("batch_size") == batch and
                row.get("status") == "complete" and row.get("samples_per_second", 0) > 0}
        if not all(phase in rows for phase in phases):
            continue
        weights = {phase: {"head": .2, "finetune": .8}[phase] for phase in phases}
        score = sum(weights.values()) / sum(weights[phase] / rows[phase]["samples_per_second"] for phase in phases)
        candidates.append({"batch_size": batch, "effective_samples_per_second": score,
                           "phase_samples_per_second": {phase: rows[phase]["samples_per_second"] for phase in phases}})
    return {"selection": max(candidates, key=lambda candidate: candidate["effective_samples_per_second"], default=None),
            "candidates": candidates, "phase_weights": {"head": .2, "finetune": .8},
            "selection_rule": "Highest measured effective examples/sec among complete safe batches; weighted 20 head/80 finetune epochs. Compare this score across residency reports."}


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batches", type=int, nargs="+", default=[128, 256, 512, 768, 1024])
    parser.add_argument("--phases", choices=["head", "finetune"], nargs="+", default=["head", "finetune"])
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--iterations", type=int, default=3)
    parser.add_argument("--max-seconds", type=float, default=600.)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--precision", choices=("fp32", "bf16"), default="fp32")
    parser.add_argument("--train-data", type=Path)
    parser.add_argument("--val-data", type=Path)
    parser.add_argument("--data-residency", choices=("ram", "compressed-ram"), default="compressed-ram")
    parser.add_argument("--exclude-failed-experts", action="store_true")
    parser.add_argument("--max-resident-gib", type=float)
    parser.add_argument("--memory-reserve-gib", type=float, default=12)
    parser.add_argument("--model-memory-reserve-gib", type=float, default=8)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args(argv)
    if (any(not 1 <= batch <= 1536 for batch in args.batches) or args.batches != sorted(set(args.batches))
            or not 0 <= args.warmup <= 10 or not 1 <= args.iterations <= 20
            or not math.isfinite(args.max_seconds) or not 1 <= args.max_seconds <= 1800
            or not 1 <= args.threads <= 20 or not 8 <= args.memory_reserve_gib <= 64
            or not 1 <= args.model_memory_reserve_gib <= 64
            or (args.max_resident_gib is not None and (not math.isfinite(args.max_resident_gib) or args.max_resident_gib <= 0))):
        parser.error("ascending unique batches 1..1536; warmup 0..10; iterations 1..20; time 1..1800s; threads 1..20; reserve 8..64 GiB")
    if bool(args.train_data) != bool(args.val_data):
        parser.error("Actual-data benchmarks require both --train-data and --val-data")
    if args.exclude_failed_experts and not args.train_data:
        parser.error("--exclude-failed-experts requires actual --train-data and --val-data")
    if args.output and args.output.exists():
        parser.error("Choose a new --output report path")
    import torch
    from drone_nav.planner_model import MODEL_CONTRACT, MobileNetWaypointPlanner
    from drone_nav.memory_guard import GIB, MemoryGuard, MemoryGuardError
    from drone_nav.planner_training import atomic_json, validate_pair
    from drone_nav.planner_precision import precision_context, validate_precision
    if not torch.backends.mps.is_available():
        parser.error("This benchmark requires Studio MPS; no CPU fallback")
    if os.environ.get("PYTORCH_ENABLE_MPS_FALLBACK", "0").lower() not in ("0", "false", ""):
        parser.error("Disable PYTORCH_ENABLE_MPS_FALLBACK")
    validate_precision(args.precision, "mps")
    torch.set_num_threads(args.threads)
    torch.use_deterministic_algorithms(True)
    started = perf_counter()
    deadline = started + args.max_seconds
    stopped = False
    stop_reason = "complete"
    results = []
    step_estimates = {}
    parameter_metadata = None
    train_data = val_data = None
    residency = {"mode": "synthetic"}
    guard = None

    def stop(signum, frame):
        nonlocal stopped, stop_reason
        stopped, stop_reason = True, signal.Signals(signum).name

    def remaining():
        return deadline - perf_counter()

    handlers = {sig: signal.signal(sig, stop) for sig in (signal.SIGINT, signal.SIGTERM)}
    try:
        guard = MemoryGuard(reserve_bytes=int(args.memory_reserve_gib * GIB))
        if args.train_data:
            from drone_nav import planner_data
            train_manifest, val_manifest = validate_pair(args.train_data, args.val_data)
            raw_bytes = sum(planner_data.estimate_resident_bytes(manifest) for manifest in (train_manifest, val_manifest))
            budget = max(0, guard.preflight(0, stage="benchmark resident data") - int(args.model_memory_reserve_gib * GIB))
            if args.max_resident_gib is not None:
                budget = min(budget, int(args.max_resident_gib * GIB))
            if args.data_residency == "ram" and raw_bytes > budget:
                raise MemoryGuardError("Raw resident data exceeds the combined safe budget; choose compressed-ram explicitly")
            dataset_class = (planner_data.ResidentPlannerDataset if args.data_residency == "ram"
                             else planner_data.CompressedResidentPlannerDataset)
            train_data = dataset_class(args.train_data, max_ram_bytes=budget, progress_callback=lambda _progress: guard.check())
            val_data = dataset_class(args.val_data, max_ram_bytes=budget - train_data.resident_bytes,
                                     progress_callback=lambda _progress: guard.check())
            guard.check(force=True)
            residency = {"mode": args.data_residency, "resident_bytes": train_data.resident_bytes + val_data.resident_bytes,
                         "raw_estimated_bytes": raw_bytes, "combined_ceiling_bytes": budget,
                         "train_samples": len(train_data), "validation_samples": len(val_data),
                         "train_manifest_sha256": train_data.manifest_hash, "validation_manifest_sha256": val_data.manifest_hash}
            if args.exclude_failed_experts:
                from drone_nav.data_selection import select_pair
                train_data, val_data = select_pair(train_data, val_data)
                residency.update(selection={"train": train_data.selection, "validation": val_data.selection},
                                 train_samples=len(train_data), validation_samples=len(val_data),
                                 resident_bytes=train_data.resident_bytes + val_data.resident_bytes)
                if residency["resident_bytes"] > budget:
                    raise MemoryGuardError("Resident data plus selection index exceeds the combined data ceiling")
        # Alternate phases so a short deadline still measures both at small batches.
        for batch in args.batches:
            for phase in args.phases:
                predicted = step_estimates.get(phase)
                if stopped or remaining() <= 0 or (predicted and remaining() < predicted[1] * batch / predicted[0] * 1.25):
                    if not stopped:
                        stop_reason = "deadline"
                    stopped = True
                    break
                model = optimizer = frames = state = targets = prediction = loss = grad_norm = None
                durations = []
                preparation_durations = []
                completed_steps = 0
                row = {"phase": phase, "batch_size": batch, "status": "partial"}
                try:
                    previous_memory = [r for r in results if r["phase"] == phase and r.get("observed_peak_driver_bytes")]
                    projected = (int(previous_memory[-1]["observed_peak_driver_bytes"] * batch / previous_memory[-1]["batch_size"] * 1.35)
                                 if previous_memory else batch * 32 * 1024 ** 2)
                    guard.preflight(projected + batch * 224 * 224 * 3, stage=f"{phase} batch {batch}")
                    torch.manual_seed(1729)
                    model = MobileNetWaypointPlanner(pretrained=False, fine_tune_blocks=3).to(device="mps", dtype=torch.float32)
                    model.configure_phase(0 if phase == "head" else 20, warmup_epochs=20)
                    model.train()
                    parameter_metadata = model.parameter_metadata()
                    row["trainable_parameters"] = parameter_metadata["trainable_parameters"]
                    optimizer = torch.optim.AdamW([
                        {"params": list(model.head.parameters()), "lr": 1e-3, "name": "head"},
                        {"params": list(model.backbone.parameters()), "lr": 1e-4, "name": "backbone"},
                    ], weight_decay=1e-4)
                    # Each step copies fresh tensors from these CPU-resident inputs.
                    if train_data is None:
                        frames = torch.randint(0, 256, (batch, 224, 224, 3), dtype=torch.uint8)
                        state = torch.randn(batch, 13)
                        targets = (torch.rand(batch, 3, 3) * 2 - 1) * torch.tensor([2., 2., .5])
                    row["observed_peak_driver_bytes"] = 0
                    row["observed_peak_allocated_bytes"] = 0
                    def sample_gpu():
                        row["observed_peak_driver_bytes"] = max(row["observed_peak_driver_bytes"], torch.mps.driver_allocated_memory())
                        row["observed_peak_allocated_bytes"] = max(row["observed_peak_allocated_bytes"], torch.mps.current_allocated_memory())
                    torch.mps.synchronize()
                    for iteration in range(args.warmup + args.iterations):
                        estimate = max(durations, default=step_estimates.get(phase, (batch, 0.))[1] * batch / step_estimates.get(phase, (batch, 0.))[0])
                        if stopped or remaining() <= max(0., estimate * 1.25):
                            if not stopped:
                                stop_reason = "deadline"
                            stopped = True
                            break
                        guard.check(force=True, mps=torch.mps)
                        torch.mps.synchronize()
                        tick = perf_counter()
                        preparation = 0.
                        if train_data is not None:
                            import numpy as np
                            ids = np.random.default_rng(1729 + iteration).integers(0, len(train_data), batch)
                            frames, state, targets = (torch.from_numpy(array) for array in train_data.batch(ids))
                            preparation = perf_counter() - tick
                        optimizer.zero_grad(set_to_none=True)
                        with precision_context(args.precision, "mps"):
                            prediction = model(frames.to("mps"), state.to("mps")).float()
                            loss = torch.nn.functional.mse_loss(prediction, targets.to("mps").float())
                        sample_gpu()
                        if not bool(torch.isfinite(prediction).all().item()):
                            raise RuntimeError("Nonfinite planner output")
                        loss_value = loss.item()
                        if not math.isfinite(loss_value):
                            raise RuntimeError("Nonfinite planner loss")
                        loss.backward()
                        sample_gpu()
                        grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
                        optimizer.step()
                        torch.mps.synchronize()
                        sample_gpu()
                        duration = perf_counter() - tick
                        guard.check(force=True, mps=torch.mps)
                        step_estimates[phase] = (batch, duration)
                        completed_steps += 1
                        row["last_loss"] = loss_value
                        row["last_unclipped_grad_norm"] = float(grad_norm.item())
                        if iteration >= args.warmup:
                            durations.append(duration)
                            preparation_durations.append(preparation)
                    row.update({"warmup_steps": min(completed_steps, args.warmup),
                                "measured_steps": len(durations),
                                "allocated_bytes": torch.mps.current_allocated_memory(),
                                "driver_allocated_bytes": torch.mps.driver_allocated_memory()})
                    if hasattr(torch.mps, "recommended_max_memory"):
                        row["recommended_max_bytes"] = torch.mps.recommended_max_memory()
                    if durations:
                        row.update(samples_per_second=batch * len(durations) / sum(durations),
                                   p50_step_ms=statistics.median(durations) * 1000.,
                                   measured_seconds=sum(durations),
                                   p50_batch_prepare_ms=statistics.median(preparation_durations) * 1000.,
                                   batch_prepare_fraction=sum(preparation_durations) / sum(durations))
                    if completed_steps == args.warmup + args.iterations:
                        row["status"] = "complete"
                except (RuntimeError, MemoryError) as error:
                    row.update(status="error", error=str(error), measured_steps=len(durations),
                               warmup_steps=min(completed_steps, args.warmup))
                    stopped = True
                    stop_reason = "memory_guard" if isinstance(error, MemoryGuardError) else "error"
                finally:
                    results.append(row)
                    del optimizer, model, frames, state, targets, prediction, loss, grad_norm
                    gc.collect()
                    torch.mps.empty_cache()
            if stopped:
                break
    except (MemoryGuardError, MemoryError) as error:
        stop_reason = "memory_guard"
        results.append({"status": "error", "stage": "resident_preflight_or_loading", "error": str(error)})
    finally:
        for sig, previous in handlers.items():
            signal.signal(sig, previous)
    complete_batches = [batch for batch in args.batches if all(any(row.get("batch_size") == batch and row.get("phase") == phase
                        and row.get("status") == "complete" for row in results) for phase in args.phases)]
    report = {
        "platform": platform.platform(), "torch": torch.__version__,
        "device": "mps", "precision": "float32" if args.precision == "fp32" else "bfloat16",
        "parameter_precision": "float32", "loss_precision": "float32", "deterministic_algorithms": True,
        "model_contract": MODEL_CONTRACT, "pretrained": False,
        "parameter_count": parameter_metadata["total_parameters"] if parameter_metadata else None,
        "elapsed_seconds": perf_counter() - started, "requested_max_seconds": args.max_seconds,
        "stop_reason": stop_reason, "configuration": {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()}, "results": results,
        "data_residency": residency, "memory": guard.report() if guard else None,
        "largest_completed_batch_both_phases": max(complete_batches, default=None),
        "throughput_recommendation": throughput_recommendation(results, args.phases),
        "note": "Actual resident mode retains both training and validation data in RAM and times randomized training batch assembly/decode, copies, forward, finite checks, backward, clipping, AdamW and MPS synchronization. Host safety probes are outside timed steps. Memory maxima are observations at allocation stages, not guaranteed instantaneous peaks. Cooperative stops cannot interrupt an in-flight MPS operation. Existing swap is baseline only; growth stops testing. Batch selection does not change training or learning rates.",
    }
    if args.exclude_failed_experts:
        report["identity"] = {"exclude_failed_experts": True, "data_selection": residency.get("selection"),
                              "train_manifest_sha256": residency.get("train_manifest_sha256"),
                              "validation_manifest_sha256": residency.get("validation_manifest_sha256")}
    if args.precision != "fp32":
        report.setdefault("identity", {})["precision"] = args.precision
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        atomic_json(args.output, report)
    print(json.dumps(report, indent=2, allow_nan=False), flush=True)
    return 3 if stop_reason == "memory_guard" else (1 if stop_reason == "error" else 0)


if __name__ == "__main__":
    raise SystemExit(main())
