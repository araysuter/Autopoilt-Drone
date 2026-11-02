#!/usr/bin/env python3
"""Bounded synthetic FP32 full-step benchmark of the current policy on Studio MPS."""
import argparse
import gc
import json
import math
import os
from pathlib import Path
import platform
import statistics
import sys
from time import perf_counter

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import torch
from drone_nav.model import MODEL_CONTRACT, NavigationPolicy


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batches", type=int, nargs="+", default=[64, 128, 256, 512, 1024])
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--iterations", type=int, default=10)
    parser.add_argument("--max-seconds", type=float, default=90.)
    args = parser.parse_args()
    if (any(b < 1 or b > 1024 for b in args.batches) or
            not 1 <= args.warmup <= 10 or not 1 <= args.iterations <= 30 or
            not 1 <= args.max_seconds <= 90):
        parser.error("batches 1..1024; warmup 1..10; iterations 1..30; time 1..90s")
    if not torch.backends.mps.is_available():
        raise RuntimeError("This benchmark requires Studio MPS; no CPU fallback")
    if os.environ.get("PYTORCH_ENABLE_MPS_FALLBACK") == "1":
        raise RuntimeError("Unset PYTORCH_ENABLE_MPS_FALLBACK for this benchmark")
    torch.manual_seed(1729)
    reference = NavigationPolicy().state_dict()
    parameter_count = sum(p.numel() for p in NavigationPolicy().parameters())
    results = []
    started = perf_counter()
    for batch in args.batches:
        if perf_counter() - started >= args.max_seconds:
            break
        torch.manual_seed(1729)
        # CPU-resident synthetic uint8 input retains per-step host-to-MPS copies.
        frames = torch.randint(0, 256, (batch, 4, 96, 96, 3), dtype=torch.uint8)
        state = torch.randn(batch, 13)
        actions = torch.rand(batch, 4) * 1.6 - .8
        model = NavigationPolicy().to("mps")
        model.load_state_dict(reference)
        optimizer = torch.optim.Adam(model.parameters(), lr=.0003)
        durations = []
        prediction = loss = None
        iterations_run = 0
        for iteration in range(args.warmup + args.iterations):
            if perf_counter() - started >= args.max_seconds:
                break
            torch.mps.synchronize()
            tick = perf_counter()
            optimizer.zero_grad(set_to_none=True)
            prediction = model(frames.to("mps"), state.to("mps"))
            loss = torch.nn.functional.mse_loss(prediction, actions.to("mps"))
            value = loss.item()
            if not math.isfinite(value):
                raise RuntimeError("Nonfinite loss")
            loss.backward()
            optimizer.step()
            torch.mps.synchronize()
            duration = perf_counter() - tick
            iterations_run += 1
            if iteration >= args.warmup:
                durations.append(duration)
        result = {"batch_size": batch, "measured_steps": len(durations),
            "warmup_steps": min(iterations_run, args.warmup),
            "allocated_bytes": torch.mps.current_allocated_memory(),
            "driver_allocated_bytes": torch.mps.driver_allocated_memory()}
        if hasattr(torch.mps, "recommended_max_memory"):
            result["recommended_max_bytes"] = torch.mps.recommended_max_memory()
        if durations:
            result.update(samples_per_second=batch * len(durations) / sum(durations),
                          p50_step_ms=statistics.median(durations) * 1000,
                          measured_seconds=sum(durations))
        results.append(result)
        del optimizer, model, frames, state, actions, prediction, loss
        gc.collect()
        torch.mps.empty_cache()
    print(json.dumps({"platform": platform.platform(), "torch": torch.__version__,
        "device": "mps", "precision": "float32", "model_contract": MODEL_CONTRACT,
        "parameter_count": parameter_count, "elapsed_seconds": perf_counter() - started,
        "results": results,
        "note": "synthetic CPU input; includes copies, forward, one loss scalar read, backward, Adam; sync after every step; memory is end-step allocation, not peak; no dataset indexing/checkpoint/evaluation"}, indent=2))


if __name__ == "__main__":
    main()
