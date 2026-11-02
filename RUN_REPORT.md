# Local prototype handoff

Implemented and smoke-tested November 1, 2026. No remote files were modified and no long run was started. No Git commit/push/PR was requested or performed.

## Verified locally

- CPython 3.10.22 on Apple Silicon; isolated `.venv` ~793 MB. PyBullet built successfully with `CFLAGS='-Dfdopen=fdopen'`. The exact dependencies are in requirements.txt, including setuptools80.9 because pinned simulator imports pkg_resources.
- Real PyBullet CtrlAviary + DSLPIDControl, not surrogate kinematics. 240 Hz physics/PID, 20 Hz learned motion targets. Physical action wrapper is world velocity xyz plus integrated yaw rate, not the upstream direction/speed action.
- 80,428 trainable parameters. RGB4x96x96 plus 13 idealized state values. Camera JPEG quality75 roundtrip is exercised; no actual video transport/H.264/latency/packet-loss test.
- Seven tests pass. They exercise real physics teacher completion on both obstacle sides, deterministic/reset visual history, temporal collection/action alignment, bounded model outputs, atomic checkpoint interruption/resume matching uninterrupted weights/optimizer/RNG on CPU, dataset mismatch rejection and unmounted NAS rejection. Independent GPT6.1 Sol review checked control semantics, privileged-input separation, temporal ordering, resume and NAS guard.
- Review found and fixed a geometry shortcut. The final wall attaches to one arena side, requiring opposite-side avoidance. Altitude violations outside fixed0.5–1.5m terminate. Initial goal/state are identical across opposing visual layouts; a tested fixed detour collides in one layout.

## Measured results, final wall-attached-v1 scene

The teacher completes 10/10 held-out seeds10000–10009, no collision, bounds exit or altitude violation, mean simulation duration7.4s.

The tiny student used four training episodes (seeds0–3), two validation episodes (1000–1001), two CPU epochs, batch32, Adam1e-3. Validation action MSE fell from0.0160903 to0.011847 after an actual checkpoint reload/resume. This is a pipeline smoke, not a trained navigation result.

| Video input | Completion | Collision | Bounds exit |
|---|---:|---:|---:|
| Normal | 2/10 | 0/10 | 8/10 |
| Blank | 0/10 | 8/10 | 0/10 |
| Shuffled donor | 0/10 | 9/10 | 1/10 |

Blank mode also has two timeouts. All modes have zero altitude violations. Ablation results show visual sensitivity with inadequate task performance; they do not certify the model. Do not use this smoke checkpoint for hardware.

Outputs: `artifacts/smoke.json`, `artifacts/teacher-eval-v1.json`, `artifacts/student-eval-v1.json`, `runs/local-smoke/{latest.pt,best.pt,config.json,manifest.json,metrics.jsonl}`. Final datasets are `data/train-v1.npz` and `data/validation-v1.npz`. Earlier files named smoke-train/smoke-validation/teacher-eval are from before final geometry and must not be used for reporting or continuation. There is no mounted-NAS roundtrip result yet. The user has now supplied `/Volumes/ML_Checkpoints`; the remote setup owner is verifying it and owns the Ubuntu reboot/CUDA check. Use the actual verified mounted checkpoint destination, not an inferred SMB path.

## Remote deployment/setup commands for coordinating chat

Copy only README.md, RUN_REPORT.md, requirements.txt, scripts/, drone_nav/, tests/ and .gitignore into each isolated remote drone workspace; omit `.venv`, datasets and old artifacts. Run from that workspace. Never install into TensorFold or an existing shared environment.

```bash
# An already available Python3.10 executable is required by this script.
DRONE_PYTHON=/absolute/path/to/python3.10 bash scripts/setup.sh
export MPLCONFIGDIR="$PWD/.runtime/matplotlib"
export XDG_CACHE_HOME="$PWD/.runtime/cache"
.venv/bin/python -m drone_nav smoke
.venv/bin/python -m pytest -q
.venv/bin/python -m drone_nav evaluate --teacher --episodes 10 --output artifacts/teacher-eval.json
```

If Python3.10 is unavailable, the setup owner can use isolated uv Python installation in the drone workspace. This is an alternative to setup.sh, with an already installed uv binary:

```bash
export UV_CACHE_DIR="$PWD/.runtime/uv-cache"
export UV_PYTHON_INSTALL_DIR="$PWD/.runtime/python"
uv venv --python 3.10 .venv
# macOS only:
# export CFLAGS='-Dfdopen=fdopen'
uv pip install --python .venv/bin/python -r requirements.txt
uv pip install --python .venv/bin/python --no-deps 'gym-pybullet-drones @ git+https://github.com/learnsyslab/gym-pybullet-drones.git@a8c238c21c7586ee1735bafb358a4d5637402f14'
uv pip check --python .venv/bin/python
```

The user subsequently selected Mac Studio training only. See FIRST_EXPERIMENT.md for the current explicit-MPS command, pooling fix, staged data collection and device preflight; do not use Ubuntu as a learner fallback. Original local smoke used CPU. No simulator GPU acceleration is claimed: rendering/physics are CPU.

After teacher/smoke tests, collect separate scene sets:

```bash
.venv/bin/python -m drone_nav collect --episodes 64 --output data/train.npz
.venv/bin/python -m drone_nav collect --start-seed 1000 --episodes 16 --output data/validation.npz
.venv/bin/python -m drone_nav train --dataset data/train.npz --eval-dataset data/validation.npz --run-dir runs/preflight --epochs 1 --max-seconds 120
.venv/bin/python -m drone_nav train --dataset data/train.npz --eval-dataset data/validation.npz --run-dir runs/preflight --epochs 2 --max-seconds 120 --resume runs/preflight/latest.pt
```

Before a long run, pass the user-supplied mounted `Checkpoints/drone-model` directory as `--nas-root`, verify files appear there, load/resume the NAS checkpoint in a bounded run, and verify NAS disconnect is surfaced rather than local mountpoint fallback. Ordinary local-path rejection has been tested; actual NAS save/load has not. Both NAS and device readiness remain the coordinating chat's gates.

The first longer run should remain imitation, with an explicit run id, scene-disjoint datasets, `--max-seconds 14400` as an upper bound, and a chosen epoch cap. Training saves every60s, at epoch completion, and on graceful SIGINT/SIGTERM. Save config, dataset manifests and evaluation JSON alongside checkpoints. Do not spend four hours merely to exhaust the allowed budget. Judge resulting closed-loop failures, then collect corrective data for the second run; no automatic PPO/distributed training.

## Remaining limits

Fixed waypoint and altitude corridor; arbitrary user waypoints/corridors are not yet an input/API. Perfect synchronous telemetry, no onboard estimator, no transport or latency. Simple static geometry and only two route classes. Data collection currently holds arrays in RAM (64 full teacher episodes approximately1.1GB raw RGB plus stacking/copy overhead); add sharding before scaling far beyond this. No real control integration, learned task reliability, GPU benchmark, NAS roundtrip, four-hour training or hardware deployment is claimed.


Current follow-up: FIRST_EXPERIMENT.md supersedes the original illustrative long-run steps. It documents the v2 stateless teacher, MPS-equivalent fixed pooling, staged correction and checkpoint selection. METRICS.md is the dashboard integration schema.
