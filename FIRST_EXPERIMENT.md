# First Studio learning experiment

Use **Mac Studio MPS for the learner**, as requested. No Ubuntu learner fallback. The coordinating remote owner reports that actual Studio MPS training, checkpoint reload/extra-epoch resume, MPS RNG persistence and local/NAS hash agreement passed. Tiny-sample throughput was277 then429samples/s; it is not a main-run prediction. Refresh the final source snapshot before launch. The local execution sandbox reports MPS unavailable, so local CPU tests cannot establish Studio GPU compatibility.

## What changed and why

The original two-epoch student completed2/10 fixed-start development scenes. A bounded40-epoch diagnostic on the same old demonstrations completed8/10, showing underfitting. Missed waypoints also exposed a teacher defect: hidden route progress could keep commanding backward motion. The v2 teacher uses current position and obstacle geometry only, with stateless recovery. It passed20/20 perturbed-start episodes. Student inputs still contain no geometry or route state.

The experiment first learns from perturbed/noisy expert demonstrations, then adds teacher labels at states visited by a mixture of the learned policy and teacher. Labels always describe the teacher's command at the recorded observation time; executed noisy/student commands are never substituted for labels. This is dataset aggregation for imitation, not reinforcement learning.

Correction is an experiment, not an assumed improvement. A tiny3-epoch warm model followed by60 epochs on only4+4 episodes achieved1/10 on a stricter, jittered development set; it is not directly comparable to the fixed-start8/10 result. Therefore the runner evaluates **both** warm and corrected models on development scenes and selects by closed-loop completion, then collision/bounds rates and final distance. The selected model alone is evaluated on the final held-out scene range. Retain all results, including regressions.

MPS fix: convolution features are exactly7x7. Adaptive average pooling7→2 uses windows0:4 and3:7. Fixed `AvgPool2d(4,stride=3)` computes the same averages and avoids the unsupported MPS adaptive-pooling case. CPU forward and backward equivalence tests pass. Parameter count remains80,428. Old checkpoints with matching strict tensor shapes are compatible with an explicit legacy warning; new checkpoints carry `model_contract=cnn96x4-state13-world-velocity-yaw-v1`. Unknown contracts fail. No real Studio MPS result is claimed by these local tests.

SciPy is now pinned1.14.1 to match the remote owner's verified environment. Copy refreshed `requirements.txt`, `drone_nav/`, `tests/`, README.md and these reports. Preserve remote data/checkpoints.

## Exact Studio commands

Run from `~/ai/drone-model` inside its isolated environment, after the remote owner has installed the refreshed source. NAS root must already exist and be verified mounted. Unset any `PYTORCH_ENABLE_MPS_FALLBACK=1` setting; the experiment explicitly rejects it.

First do the short actual-device, NAS-backed end-to-end check:

```bash
export MPLCONFIGDIR="$PWD/.runtime/matplotlib"
export XDG_CACHE_HOME="$PWD/.runtime/cache"
.venv/bin/python -m pytest -q
.venv/bin/python -m drone_nav experiment \
  --run-dir runs/studio-preflight-v2 \
  --nas-root /Volumes/ML_Checkpoints/drone-model \
  --device mps --max-seconds 180 \
  --train-episodes 4 --validation-episodes 2 --correction-episodes 4 \
  --warm-epochs 3 --final-epochs 3 --selection-episodes 2 --eval-episodes 2
```

This exercises actual model backward, save/reload, corrective collection, development selection, held-out ablations, metrics and NAS sync. Inspect `experiment.json` for complete status and both training logs. Report measured `samples_per_second`, epoch duration and MPS device fields; confirm checkpoints are on NAS. The reported device/NAS preflight gate is satisfied; after copying the final source, run the refreshed bounded preflight if the orchestration changes have not yet been exercised there.

Then launch the first user-authorized experiment in the existing Studio tmux session:

```bash
.venv/bin/python -m drone_nav experiment \
  --run-dir runs/studio-imitation-001 \
  --nas-root /Volumes/ML_Checkpoints/drone-model \
  --device mps --max-seconds 14400 \
  --train-episodes 64 --validation-episodes 16 --correction-episodes 64 \
  --warm-epochs 60 --final-epochs 160 \
  --selection-episodes 10 --eval-episodes 20 --eval-start-seed 30000
```

Existing run names are refused. Do not rerun with the same run id. If interrupted, use each stage's recorded command in experiment.json and training `--resume latest.pt` with unchanged dataset/device/threads/batch/lr/patience; the outer orchestrator does not automatically resume a whole experiment. `--initialize` loads weights with fresh optimizer for a changed dataset; it is distinct from resume.

## Budget and feasibility

- Initial64 episodes use seeds0–63; validation16 uses1000–1015. Both have position jitter±0.2m (z capped±0.1m), yaw jitter±0.15rad, and independent executed-command noiseσ0.08 in physical action units.
- Warm stage: up to60 epochs, batch64, Adam3e-4, validation patience15, maximum3000s (or35% of remaining useful budget on shorter runs).
- Correction64 episodes: seeds2000–2063, teacher execution probability0.5 per action, otherwise learned execution; same jitter/noise. All actions retain current-state teacher labels.
- Combined stage: initial+correction examples, fresh optimizer initialized from warm best, at most160 epochs, same batch/lr/patience. Validation remains disjoint.
- Shared collection budget1200s across the three collections. Training uses remaining budget while reserving600s for final development selection and held-out evaluation. Warm development selection uses previously inspected seeds10000–10009; final held-out seeds30000–30019. All evaluation includes normal, blank and shuffled video, matched jittered starts and the same fixed altitude constraint.
- Checkpoint cadence60s plus every completed epoch and graceful stop. `--max-seconds 14400` is a shared soft wall budget; child shutdown may need up to30s to preserve a checkpoint. NPZ merge and final NAS metadata sync are not forcibly interruptible. Report actual elapsed time, not a promised hard four-hour kill.
- Epoch/patience caps can finish much earlier than four hours; do not idle or repeat merely to consume the allowance. Source refuses configurations projecting more than8GiB raw recorded RGB; default worst-case is~5.93GiB before early episode completion, plus stacking/merge memory. Disk use remains far below100GB. No public dataset download is needed.
- Measured local CPU feasibility: complete tiny4/2/4-scenes,3+3-epoch pipeline took30.8s before adding development-selection phases. A diagnostic combined set processed~1150 samples/s on CPU with two threads; this does not predict Studio MPS speed. Default collection is expected to be minutes rather than hours, but the actual Studio preflight is the authority for scheduling.

## Outputs and dashboard interface

Local root: `~/ai/drone-model/runs/studio-imitation-001/`. NAS root: `/Volumes/ML_Checkpoints/drone-model/studio-imitation-001/` with warm/final checkpoint subdirectories. The runner mirrors checkpoints, JSON, JSONL and logs; recorded NPZ datasets remain on the Studio's local disk and must be retained for exact training resume. No automatic NAS dataset backup is claimed.

See METRICS.md for the file schema. The Sites dashboard executor owns the frontend and authenticated outbound uploader. It should read these files from a separate process; uploader/network errors must never enter the learner's control path. No frontend or network uploader is implemented here.
