#!/usr/bin/env python3
"""Bounded synthetic FP32 planner training benchmark on Studio MPS; no downloads."""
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


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batches", type=int, nargs="+", default=[16, 32, 64, 128, 256, 512])
    parser.add_argument("--phases", choices=["head", "finetune"], nargs="+", default=["head", "finetune"])
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--iterations", type=int, default=3)
    parser.add_argument("--max-seconds", type=float, default=120.)
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args(argv)
    if (any(not 1 <= batch <= 512 for batch in args.batches)
            or not 0 <= args.warmup <= 10 or not 1 <= args.iterations <= 20
            or not math.isfinite(args.max_seconds) or not 1 <= args.max_seconds <= 180
            or not 1 <= args.threads <= 16):
        parser.error("batches 1..512; warmup 0..10; iterations 1..20; time 1..180s; threads 1..16")
    import torch
    from drone_nav.planner_model import MODEL_CONTRACT, MobileNetWaypointPlanner
    if not torch.backends.mps.is_available():
        parser.error("This benchmark requires Studio MPS; no CPU fallback")
    if os.environ.get("PYTORCH_ENABLE_MPS_FALLBACK", "0").lower() not in ("0", "false", ""):
        parser.error("Disable PYTORCH_ENABLE_MPS_FALLBACK")
    torch.set_num_threads(args.threads)
    torch.use_deterministic_algorithms(True)
    started = perf_counter()
    deadline = started + args.max_seconds
    stopped = False
    stop_reason = "complete"
    results = []
    step_estimates = {}
    parameter_metadata = None

    def stop(signum, frame):
        nonlocal stopped, stop_reason
        stopped, stop_reason = True, signal.Signals(signum).name

    def remaining():
        return deadline - perf_counter()

    handlers = {sig: signal.signal(sig, stop) for sig in (signal.SIGINT, signal.SIGTERM)}
    try:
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
                completed_steps = 0
                row = {"phase": phase, "batch_size": batch, "status": "partial"}
                try:
                    torch.manual_seed(1729)
                    model = MobileNetWaypointPlanner(pretrained=False, fine_tune_blocks=3).to("mps")
                    model.configure_phase(0 if phase == "head" else 20, warmup_epochs=20)
                    model.train()
                    parameter_metadata = model.parameter_metadata()
                    row["trainable_parameters"] = parameter_metadata["trainable_parameters"]
                    optimizer = torch.optim.AdamW([
                        {"params": list(model.head.parameters()), "lr": 1e-3, "name": "head"},
                        {"params": list(model.backbone.parameters()), "lr": 1e-4, "name": "backbone"},
                    ], weight_decay=1e-4)
                    # Each step copies fresh tensors from these CPU-resident inputs.
                    frames = torch.randint(0, 256, (batch, 224, 224, 3), dtype=torch.uint8)
                    state = torch.randn(batch, 13)
                    targets = (torch.rand(batch, 3, 3) * 2 - 1) * torch.tensor([2., 2., .5])
                    torch.mps.synchronize()
                    for iteration in range(args.warmup + args.iterations):
                        estimate = max(durations, default=step_estimates.get(phase, (batch, 0.))[1] * batch / step_estimates.get(phase, (batch, 0.))[0])
                        if stopped or remaining() <= max(0., estimate * 1.25):
                            if not stopped:
                                stop_reason = "deadline"
                            stopped = True
                            break
                        torch.mps.synchronize()
                        tick = perf_counter()
                        optimizer.zero_grad(set_to_none=True)
                        prediction = model(frames.to("mps"), state.to("mps"))
                        if not bool(torch.isfinite(prediction).all().item()):
                            raise RuntimeError("Nonfinite planner output")
                        loss = torch.nn.functional.mse_loss(prediction, targets.to("mps"))
                        loss_value = loss.item()
                        if not math.isfinite(loss_value):
                            raise RuntimeError("Nonfinite planner loss")
                        loss.backward()
                        grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
                        optimizer.step()
                        torch.mps.synchronize()
                        duration = perf_counter() - tick
                        step_estimates[phase] = (batch, duration)
                        completed_steps += 1
                        row["last_loss"] = loss_value
                        row["last_unclipped_grad_norm"] = float(grad_norm.item())
                        if iteration >= args.warmup:
                            durations.append(duration)
                    row.update({"warmup_steps": min(completed_steps, args.warmup),
                                "measured_steps": len(durations),
                                "allocated_bytes": torch.mps.current_allocated_memory(),
                                "driver_allocated_bytes": torch.mps.driver_allocated_memory()})
                    if hasattr(torch.mps, "recommended_max_memory"):
                        row["recommended_max_bytes"] = torch.mps.recommended_max_memory()
                    if durations:
                        row.update(samples_per_second=batch * len(durations) / sum(durations),
                                   p50_step_ms=statistics.median(durations) * 1000.,
                                   measured_seconds=sum(durations))
                    if completed_steps == args.warmup + args.iterations:
                        row["status"] = "complete"
                except (RuntimeError, MemoryError) as error:
                    row.update(status="error", error=str(error), measured_steps=len(durations),
                               warmup_steps=min(completed_steps, args.warmup))
                finally:
                    results.append(row)
                    del optimizer, model, frames, state, targets, prediction, loss, grad_norm
                    gc.collect()
                    torch.mps.empty_cache()
            if stopped:
                break
    finally:
        for sig, previous in handlers.items():
            signal.signal(sig, previous)
    print(json.dumps({
        "platform": platform.platform(), "torch": torch.__version__,
        "device": "mps", "precision": "float32", "deterministic_algorithms": True,
        "model_contract": MODEL_CONTRACT, "pretrained": False,
        "parameter_count": parameter_metadata["total_parameters"] if parameter_metadata else None,
        "elapsed_seconds": perf_counter() - started, "requested_max_seconds": args.max_seconds,
        "stop_reason": stop_reason, "configuration": vars(args), "results": results,
        "note": "Synthetic CPU input; includes host copies, forward, finite output/loss checks, backward, aggregate gradient norm clipping, AdamW, and MPS synchronization each step. Memory is end-step allocation, not peak. Cooperative deadline stops before estimated next steps; an in-flight MPS step cannot be interrupted. No dataset indexing, checkpoint, or evaluation timing.",
    }, indent=2, allow_nan=False), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
