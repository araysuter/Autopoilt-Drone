# Studio MPS throughput benchmark — staged, not applied to training

The completed experiment remains unchanged. The benchmark was initially isolated from production. Its measured single-loss-read improvement has now been applied to training.py; see PERFORMANCE_RESULTS.md for results and the bounded Studio rollout check. Model.py, selected checkpoints, batch size and precision remain unchanged. SOURCE_MANIFEST.sha256 now identifies the updated source. Do not launch a second long run solely from microbenchmark results; first review the completed navigation experiment.

## Findings from the benchmark baseline source

The benchmark baseline trainer uses batch64 for the staged experiment, two CPU threads, FP32, Adam, deterministic algorithms, NumPy arrays loaded fully into RAM, and direct per-batch indexing/transfers. There is no DataLoader, so increasing worker count cannot fix this path without redesign.

1. Each batch allocates NumPy gathers for frames/state/actions, wraps them as CPU tensors, then transfers each to MPS. Unified physical memory does not imply these PyTorch tensors have zero transfer/indexing/dispatch cost. A host tensor cache or resident uint8 MPS cache is worth measuring.
2. `if not torch.isfinite(loss)` reads a device scalar before backward; `loss.item()` reads it again after the optimizer step. The benchmark's one-read alternative fetches the scalar once before backward, checks Python `math.isfinite`, and uses that same value for metrics. It preserves pre-backward loss checking; it is not an unsafe skip-checks throughput result. This is the only benchmarked change now adopted; see PERFORMANCE_RESULTS.md.
3. Model preprocessing permutes/reshapes four RGB frames and converts uint8 to float on each forward. Caching preconverted FP32 images would quadruple image storage; it is deliberately excluded from this first modest matrix. Cache remains uint8 and the same model preprocessing runs in every candidate.
4. Per-epoch best/latest checkpoint and NAS metadata writes affect wall throughput. The microbenchmark excludes storage so it can isolate compute/input/sync costs. Production epoch metrics include validation and some checkpoint overhead; they are not directly comparable to isolated update throughput.
5. The small CNN may be overhead-sensitive. A busy GPU, larger batch, or low ANE power does not by itself identify the bottleneck or prove M5 GPU Neural Accelerator use. No model-size increase is proposed.

## Run only on idle Studio

The coordinating chat reports the first experiment exited successfully; verify there is no new learner before running. Copy only the new benchmark module, test and plan into `~/ai/drone-model`. No package installation or source-model mutation is required. Use a unique output filename. The selected production checkpoint is read only; an independent model/Adam instance is reset for every variant and never saved over it.

Start with FP32, batches32/64/128, 12 measured updates after3 warmups; six pipeline/check combinations per batch, maximum300s:

```bash
.venv/bin/python -m drone_nav.benchmark \
  --dataset runs/studio-imitation-001/combined.npz \
  --eval-dataset runs/studio-imitation-001/validation.npz \
  --checkpoint runs/studio-imitation-001/final/best.pt \
  --output runs/performance/studio-fp32-001.json \
  --confirm-studio-idle --batch-sizes 32 64 128 \
  --max-samples 4096 --steps 12 --warmup 3 --max-seconds 300
```

Review FP32 equivalence and memory first. Then, if desired, test BF16 first and FP16 with actual GradScaler support, with a single representative batch64 and maximum180s:

```bash
.venv/bin/python -m drone_nav.benchmark \
  --dataset runs/studio-imitation-001/combined.npz \
  --eval-dataset runs/studio-imitation-001/validation.npz \
  --checkpoint runs/studio-imitation-001/final/best.pt \
  --output runs/performance/studio-amp-001.json \
  --confirm-studio-idle --batch-sizes 64 --include-amp \
  --max-samples 4096 --steps 12 --warmup 3 --max-seconds 180
```

The AMP command first records FP32 references, then BF16, then FP16. Unsupported dtype/autocast/scaler/backward operations are recorded as `unsupported_or_failed`; there is no software or CPU fallback. Do not force-enable fallback. The script records the actual installed Torch/Python/macOS/chip context, Torch build config, reported MPS autocast availability, observed first-convolution dtype, source hashes and dataset/checkpoint hashes. Prior remote setup used PyTorch2.8.0/Python3.10 and SciPy1.14.1; the report, not this historical context, determines actual versions. Documentation for2.9 does not establish installed2.8 support.

Optionally test batch256 only if memory and FP32 trends justify it; do not assume it helps. CLI limits cap batch512,8192 cached examples,1GiB default MPS cache and900s maximum requested budget. A batch that overruns the shared time limit is detected after it returns; this is a bounded short-work matrix, not a hard GPU-kernel kill watchdog.

## Interpretation and adoption gates

Each FP32 batch size has its own reference: NumPy pipeline + original strict two-read check. All candidates start from the same checkpoint with a fresh optimizer and the same ordered replay batches. Warmup weights/optimizer are discarded before measurement. Explicit `torch.mps.synchronize()` surrounds measured work; setup/warmup time is reported separately. Resident caching's one-time cost is excluded from samples/sec and must be amortized over realistic epochs.

- Compare pipelines/check styles **within the same batch size** for FP32 equivalence. Prediction and weight checks use rtol1e-4/atol1e-5 and report actual maximum/RMS errors; inspect failures rather than accepting speed alone. Batch-size changes alter optimizer trajectory and do not preserve the current science comparison merely because they are FP32.
- `samples_per_second` includes gathers, transfers, forward, finite-loss checking, backward, optimizer and scalar metrics. `optimizer_updates` must equal measured steps for an unqualified comparison. FP16 GradScaler can skip updates; such a result is not faster equivalent training.
- AMP is approximate. Confirm actual convolution dtype, finite losses/weights/probe evaluation, update count, prediction deviation and eval MSE. The probe uses at most64 recorded held-out examples; it is a numerical screen, not a navigation quality result. Full scene-disjoint training/closed-loop normal/blank/shuffle evaluation is required before adopting a dtype or larger batch.
- `sampled_peak_memory` is sampled allocator/driver memory, not a true hardware high-water measurement. GPU power/utilization and thermal evidence may be collected externally as supporting context, but are not throughput or accelerator-dispatch proof.
- Repeat the winning FP32 same-batch variant at least twice on idle Studio if differences are small. Prefer the simplest measured win. The single-read patch retains existing model contracts and resume identity. Cached-input changes remain unadopted pending a measurable benefit.

Checkpoint/metadata/NAS timing remains a separate production concern. No training-side network uploader or competing dashboard is introduced. The benchmark's atomic JSON report is available to the existing dashboard executor as an optional diagnostic artifact.

References supplied by the coordinating research task: [Apple WWDC2026 M5 GPU acceleration session](https://developer.apple.com/videos/play/wwdc2026/330/). See the installed-version [PyTorch AMP documentation](https://docs.pytorch.org/docs/2.8/amp.html) and [MPS reference](https://docs.pytorch.org/docs/2.8/mps.html). None proves this CNN dispatches to M5 Neural Accelerators; no accelerator-enable switch is claimed.
