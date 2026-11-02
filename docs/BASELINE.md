# Visual waypoint navigation prototype

A simulator-only starting point for a learned base-station navigator. Four recent compressed-camera frames and timestamped idealized telemetry go into one small CNN; world velocity and yaw-rate commands go to a conventional flight controller. There is no learned drone-side encoder or real-vehicle connection.

The first task is reaching `[4,0,1]` around a static wall. A wall offset alternates sides while initial goal and telemetry remain identical. The temporary geometric teacher knows the obstacle; the student sees only RGB and telemetry. This is an imitation baseline, not evidence of reliable learned navigation. Measure closed-loop success before expanding training.

Current next run: [Studio experiment plan](../FIRST_EXPERIMENT.md), with [dashboard metrics schema](../METRICS.md). The learner for this experiment runs on the Mac Studio with explicit MPS; no Ubuntu learner fallback.

## Setup and bounded checks

Use Python 3.10 and `bash scripts/setup.sh`. The pinned simulator revision is `a8c238c21c7586ee1735bafb358a4d5637402f14`; current upstream main has a different Python/dependency baseline. Linux needs a C/C++ toolchain if PyBullet builds from source. Apple Silicon builds use the upstream-recommended `CFLAGS='-Dfdopen=fdopen'`. PyTorch CPU works on either target; CUDA must pass an actual tensor operation before choosing `--device cuda`.

```bash
.venv/bin/python -m drone_nav smoke
.venv/bin/python -m pytest -q
.venv/bin/python -m drone_nav evaluate --teacher --episodes 10 --output artifacts/teacher-eval.json
.venv/bin/python -m drone_nav collect --episodes 8 --output data/train.npz
.venv/bin/python -m drone_nav collect --start-seed 1000 --episodes 4 --output data/validation.npz
.venv/bin/python -m drone_nav train --dataset data/train.npz --eval-dataset data/validation.npz --run-dir runs/smoke --epochs 1 --max-seconds 120
.venv/bin/python -m drone_nav train --dataset data/train.npz --eval-dataset data/validation.npz --run-dir runs/smoke --epochs 2 --max-seconds 120 --resume runs/smoke/latest.pt
.venv/bin/python -m drone_nav evaluate --checkpoint runs/smoke/latest.pt --episodes 10 --output artifacts/student-eval.json
```

Evaluation runs the same held-out scene seeds with normal, blank, and shuffled donor video. Report success, collision, final distance, bounds exits, altitude violations, and simulated duration. Compare identical seeds; a short smoke run is not a performance claim. Validation scenes are excluded from training; final evaluation defaults to a third seed range. Never train on that final set when comparing improvements. A second run should address measured failures with corrective data, rather than automatically switching to reinforcement learning.

## Observation and control contract

- Observation: RGB `uint8[4,96,96,3]`, state `float32[13]`, simulation timestamp, four frame timestamps. Each frame is JPEG encoded/decoded at quality 75, modeling compressed imagery without transport delay or H.264 artifacts.
- State, in order: relative goal xyz (m), world velocity xyz (m/s), roll/pitch/yaw (rad), world angular velocity xyz (rad/s), altitude (m). Fixed normalization lives in the model checkpoint. The waypoint encodes desired altitude; the environment terminates outside the fixed 0.5–1.5 m altitude corridor. This first interface does not yet accept arbitrary altitude corridors.
- Action: world vx/vy/vz (m/s) plus yaw Euler rate (rad/s), bounded by `[0.8,0.8,0.5,1.0]`. This is our wrapper contract, not `VelocityAviary`'s direction/speed action. `CtrlAviary` receives RPM from `DSLPIDControl` at 240 Hz; the learned policy runs at 20 Hz. Yaw rate integrates into a yaw attitude target.
- Data row: observation at t, teacher command at t, then physics advances. Camera and telemetry share simulation time. Reset repeats the first image four times at t=0 and clears all history.
- Telemetry is idealized simulator state standing in for an onboard estimator. Obstacle geometry, collision distances, route progress and teacher actions never enter student inputs. No sensor noise, delay, packet loss, state estimator, wind or moving obstacles yet.

## Checkpoints, storage, and longer runs

Training writes atomic `latest.pt` and validation-best `best.pt`, with model, optimizer, RNG, config, dataset content hashes and batch offset. Each run also records config.json, manifest.json and metrics.jsonl; these sync with checkpoints. Resume retains deterministic sample order on a fixed device/software stack. It does not restore a live physics episode; training uses fixed recorded examples. Cross-device numerical equivalence is not promised. Load only trusted checkpoints.

Local files go in `runs/<run-id>`. Periodic checkpoints default to every 60 seconds (checked after a minibatch). Once the NAS is mounted and write/read/resume verified, use `--nas-root /actual/mounted/Checkpoints/drone-model` to mirror checkpoints into `<nas-root>/<run-id>`. Missing paths or paths outside a distinct mounted filesystem are rejected, including on every sync; failures are surfaced after preserving the local checkpoint. Other artifacts should be copied to the same run directory by the operator. The NAS root must already exist: the tool never creates a fake local mountpoint.

`--max-seconds 14400` bounds a future authorized four-hour training run; SIGINT/SIGTERM finish the current minibatch and save. GPU work cannot be forcibly interrupted mid-kernel. Start no long run until save/resume and actual NAS synchronization pass. Collection is separately bounded by episodes and steps; it holds its arrays in RAM, so start small. Eight 400-step episodes have at most ~354 MB raw RGB history; NPZ compression reduces disk size. This prototype deliberately does not download large public datasets. For larger collection, add sharding before growing beyond RAM.

The simulator and PID implementation are from [gym-pybullet-drones](https://github.com/learnsyslab/gym-pybullet-drones/tree/a8c238c21c7586ee1735bafb358a4d5637402f14). Its current [installation guidance](https://github.com/learnsyslab/gym-pybullet-drones#installation) documents the macOS build flag. This document records the original baseline contract. See the root README and Studio runbook for current repository and deployment status.
