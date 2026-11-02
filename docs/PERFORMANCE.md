# Studio simulation performance

Keep Python orchestration and PyTorch MPS training for the present contract. The
current simulator already calls native Bullet physics and a native CPU renderer;
changing the host language alone does not move either to the GPU. A Rust viewer
may be useful for presentation, but it does not establish faster training or
camera generation. A C++ trainer would still need an accelerated tensor backend.

## Measured on the Studio, 2026-11-02

Bounded headless **expert** simulation, Apple M5 Max, macOS 27.0.1 arm64,
PyTorch 2.8.0 with MPS available. Five warmup commands, then 100 measured commands,
96x96 RGB with the existing JPEG roundtrip, 12 physics/PID ticks per command.
No learned-policy inference, GUI, video encoding, data saving, or training was
included. Existing checkpoints and datasets were untouched.

| Work | Wall time | Share of measured total |
| --- | ---: | ---: |
| Whole loop | 221.2 ms | 100% |
| Camera total | 132.7 ms | 60.0% |
| Native TinyRenderer (inside camera total) | 70.0 ms | 31.7% |
| Camera setup, JPEG and array handling (camera remainder) | 62.7 ms | 28.4% |
| PID control | 62.5 ms | 28.2% |
| Aviary physics step | 19.0 ms | 8.6% |
| Contact queries | 1.1 ms | 0.5% |
| Expert action | 1.2 ms | 0.5% |

100 commands advanced five simulated seconds in 0.221 wall seconds:
**452 commands/s, 22.6 times real time**. Nested camera timings must not be added
to camera total. The remainder is not a pure JPEG measurement. This short sample
establishes where time went in this toy scene, not sustained throughput under
concurrent training or a benchmark of alternative engines/languages. Timing
wrappers add small overhead. GUI performance was not measured.

Local and Studio `drone_nav/sim.py` matched SHA-256
`d1807c2a14c24be3dfaa2cd54edf58c4a90fcb7c470befbdb65d1be0cb09187c`.

## Recommended order

1. Keep training on Studio MPS. The existing [throughput report](../PERFORMANCE_RESULTS.md)
   reports a 5–10% gain from eliminating duplicate loss scalar reads and roughly
   20,000 samples/s at batch128; those are prior reported results, not a training
   measurement repeated here. Batch changes require quality comparison and a new
   run, preserving the established optimizer trajectory and checkpoints.
2. Profile camera setup and JPEG separately before editing them. Removing JPEG
   changes the observation distribution and requires a new contract/run. A GPU
   renderer must be compared visually and behaviorally because it may also change
   observations. Keep data collection headless and preview only selected runs.
3. Profile the Python PID implementation before considering a narrow compiled
   control loop. PID consumed more than three times the entire aviary-step time;
   optimizing native physics alone cannot address most of this sample.
4. Benchmark any Rust/Metal viewer as a separate optional viewer. Preserve the
   existing frame/state/action/checkpoint interfaces. For larger scenes, compare
   native GPU camera alternatives with sustained end-to-end collection and policy
   quality measurements before choosing an engine migration.

## Larger batch benchmark, same Studio and date

A fresh synthetic FP32 benchmark of the current 80,428-parameter policy measured
complete training steps: CPU-resident uint8 frames/state/actions copied to MPS,
forward, MSE, one finite loss scalar read, backward, and Adam at learning rate
0.0003. Each batch started from identical model weights with a fresh optimizer;
five warmup steps preceded 30 measured steps. MPS was explicitly synchronized
around every timed step, and CPU fallback was refused.

| Batch | Samples/s | Median step |
| ---: | ---: | ---: |
| 64 | 16,095 | 3.89 ms |
| 128 | 24,821 | 5.15 ms |
| 256 | 30,908 | 8.08 ms |
| 512 | 37,196 | 13.74 ms |
| 1024 | 39,767 | 25.59 ms |

**1024 is the fastest tested throughput candidate**, about 2.47 times batch64.
Batch512 delivers 93.5% of batch1024 throughput with half as many samples per
optimizer update. A preceding ten-step sweep showed the same ranking. These are
short synthetic measurements, not a sustained real-dataset training run. Dataset
indexing, evaluation and checkpoint overhead were excluded. GPU utilization was
not sampled; higher samples/s does not establish a particular utilization level.

End-step Metal driver allocation was about 1.1 GB through batch512 and 2.18 GB at
batch1024; the reported recommended maximum was 55.7 GB. These are **not peak
memory measurements**. The 30-step sweep completed in 3.37 seconds including setup.

Use batch1024 as the next throughput experiment candidate with a fresh run ID;
validate policy success/collision rates against the batch64 baseline before
selecting it. Larger batches change update counts and optimization behavior.
This benchmark establishes no accuracy equivalence and no automatic learning
rate scaling rule. A larger future model needs its own batch sweep.

```sh
.venv/bin/python scripts/benchmark-batches.py --iterations 30 --max-seconds 90
```

The script generates synthetic inputs locally, writes only JSON to stdout, and
never loads or saves checkpoints or datasets. Batch sizes are capped at 1024,
measured iterations at 30, and the loop time budget at 90 seconds (checked between
steps). It requires MPS and does not change existing training runs.

## Reproduce

From the Studio checkout with simulator dependencies installed:

```sh
.venv/bin/python scripts/profile-simulation.py --steps 100
```

The script writes JSON to stdout, uses a headless expert, and creates no datasets,
checkpoints, videos, or NAS directories. `--steps` is bounded to 1–1000. It does
not benchmark or modify the training process.

## Backend references

The [official PyBullet guide](https://github.com/bulletphysics/bullet3/blob/master/docs/pybullet_quickstart_guide/PyBulletQuickstartGuide.md.html)
documents its Bullet C-API wrapper, CPU TinyRenderer, and OpenGL visualization.
The [PyTorch MPS documentation](https://docs.pytorch.org/docs/stable/notes/mps.html)
describes GPU execution through MPS Graph and tuned Metal Performance Shaders
kernels. These describe backend architecture, not measured speedups for this model.
