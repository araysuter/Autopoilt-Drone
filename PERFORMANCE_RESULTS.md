# Studio throughput result and applied change

The coordinating remote owner reports60 completed Studio benchmark variants, with no unsupported operations or non-finite results. Repeated FP32 batch64 measurements showed approximately5–10% higher samples/sec using one loss scalar read, with matching numerical results. Batch128 reached roughly20,000 samples/sec but changes the optimizer trajectory. BF16 gave no clear substantial gain and introduced numerical differences; FP16 was slower. These are reported Studio results, not measurements from this workspace.

Only the equivalent scalar-read improvement is applied to `drone_nav/training.py`:

1. Read `loss.item()` once before backward.
2. Check that Python scalar with `math.isfinite` before backward/optimizer.
3. Reuse the same scalar for accumulated training MSE.

The model, normalization, actions, optimizer, dataset ordering, checkpoint contract, FP32 precision and staged experiment batch64 remain unchanged. No input cache, AMP, larger batch or accelerator-routing environment variable is adopted. No M5 Neural Accelerator dispatch claim follows from these results. Selected production checkpoints remain read only.

Focused validation:11 trainer tests pass, including deterministic interrupted model/optimizer/RNG recovery and three new NaN/+Inf/−Inf tests proving exactly one scalar read and no backward/optimizer call for non-finite losses. The remote isolated benchmark already compared the corresponding one-read path numerically against the old FP32 path; actual Studio source smoke remains the final rollout check.

## Remote sync and bounded Studio smoke

Copy refreshed `drone_nav/training.py`, `tests/test_training.py` and SOURCE_MANIFEST.sha256 (plus reports if desired) into `~/ai/drone-model`. All other executable files in the source manifest are unchanged. Verify source hashes there:

```bash
shasum -a 256 -c SOURCE_MANIFEST.sha256
.venv/bin/python -m pytest -q tests/test_training.py
```

Then run a new, isolated MPS smoke directory using weights initialized from the immutable selected checkpoint, with FP32/batch64 retained. Existing names are refused operationally; choose a new name if this smoke was already run.

```bash
.venv/bin/python -m drone_nav train \
  --dataset runs/studio-imitation-001/combined.npz \
  --eval-dataset runs/studio-imitation-001/validation.npz \
  --initialize runs/studio-imitation-001/final/best.pt \
  --run-dir runs/studio-single-read-smoke \
  --nas-root /Volumes/ML_Checkpoints/drone-model \
  --device mps --batch-size 64 --learning-rate .0003 \
  --epochs 1 --max-seconds 60 --checkpoint-seconds 60
```

Confirm finite epoch metrics, device=mps, local/NAS checkpoint hash agreement, and unchanged hash for `studio-imitation-001/final/best.pt`. No new long experiment is launched by this change. Batch128 is an optional candidate for a future run with explicit training/evaluation quality comparison, not a continuation of the same batch64 trajectory.
