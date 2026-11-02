# Autopoilt Drone

Simulator-first visual waypoint navigation, developed and trained on the Mac Studio. Code lives in this private GitHub repository; checkpoints and datasets stay on Studio/NAS storage. The browser dashboard reads training results over Tailscale.

## What works today

| Component | Current implementation |
| --- | --- |
| Flight simulation | Python interface to PyBullet native physics and CPU camera rendering; 240 Hz physics/PID |
| Trained baseline | 80,428-parameter CNN, four 96×96 RGB frames plus 13 state values, 20 Hz velocity/yaw-rate output |
| Outdoor environments | Original grove/yard/slalom plus a versioned 20-layout suite with varied geometry, seeded appearance and corrective demonstrations |
| Training | PyTorch MPS on the Mac Studio; imitation learning, checkpoints and NAS copies |
| Local dashboard | Read-only Python HTTP server, run/epoch/loss/evaluation views, Tailscale-only launch option |
| Optional cloud dashboard | Existing owner-private Sites dashboard source in `dashboard/` |
| Optional off-site backup | Selected completed-run artifacts to an existing private Hugging Face bucket |

The small wall baseline is preserved. A separate **4,949,817-parameter MobileNetV3-Large waypoint planner** now supports 224×224 RGB, 13 telemetry values, 10 Hz planning, 80 Hz mathematical tracking and 240 Hz physics/PID. Its trainer, physical demonstrations and held-out evaluator are implemented. Successful expert rollouts and low imitation loss do not establish learned outdoor navigation; inspect learned-policy evaluation separately. Fisheye experiments remain future work.

See [MobileNet planner operations](docs/MOBILENET.md) for the new dataset, training and checkpoint contract.

## Run on the Mac Studio

Download dependencies, pretrained weights and datasets directly on the Studio. Do not use a laptop as a download relay. Clone this private repository there after configuring GitHub access:

```bash
git clone https://github.com/araysuter/Autopoilt-Drone.git ~/ai/drone-model
cd ~/ai/drone-model
bash scripts/setup.sh
bash scripts/studio-start.sh check
bash scripts/studio-start.sh dashboard
```

An existing Studio project at that path should be updated in place after checking its source changes; never delete its `.venv`, `runs`, `.runtime`, or data to recreate a checkout. The dashboard command prints its private Tailscale URL. It works independently of the hosted Sites dashboard.

To check the full MPS/NAS pipeline, then start a fresh baseline experiment:

```bash
bash scripts/studio-start.sh preflight
bash scripts/studio-start.sh status
# After the preflight has completed successfully:
bash scripts/studio-start.sh train
```

Training uses a new run id, explicit MPS, a required mounted NAS and a four-hour soft cap. It may finish much sooner. The default launch trains the **existing wall baseline**. Main runs start at batch 512, a measured throughput candidate whose policy quality must be checked; preflight uses batch 64. To collect and train across the three outdoor families, use a fresh run:

```bash
DRONE_ENVIRONMENT=mixed DRONE_BATCH_SIZE=512 bash scripts/studio-start.sh train
```

This launcher trains the small CNN. Use the separate MobileNet commands linked above for waypoint planning. Outdoor baseline defaults use 12 initial, 6 validation and 12 corrective episodes, at most 1200 steps per episode, with disjoint seed ranges. [Studio operations](docs/STUDIO.md) explains tmux, logs, stopping, checkpointing and stage resume.

## Explore richer scenes

```bash
.venv/bin/python -m drone_nav.scenes --seed 42 --output outputs/outdoor-42.png
.venv/bin/python -m drone_nav.scenes --seed 43 --output outputs/outdoor-43.json
```

For optional videos install `requirements-video.txt` on the Studio and use an `.mp4` output. [Scene documentation](docs/SIMULATION.md) explains geometry, clearance, reproducibility and physical expert evaluation. Geometric PNG/MP4 previews are distinct from actual physical rollouts. The simulator is not Unreal Engine or browser JavaScript. HTML/JavaScript displays metrics; PyBullet runs the simulation on the Studio.

## Storage and backups

- GitHub: source, tests, configuration and runbooks.
- Studio: active data/checkpoints/metrics under `runs/<run-id>`.
- NAS: verified copies under `/Volumes/ML_Checkpoints/drone-model/<run-id>`.
- Hugging Face: optional selected-artifact backup in `araysuter/Autopoilt-Drone`.

Never commit credentials, raw datasets, checkpoint binaries or generated videos. See [storage and backup](docs/STORAGE.md) for opt-in upload, privacy and restore verification.

## Development and validation

```bash
.venv/bin/python -m pytest -q
.venv/bin/python -m drone_nav smoke
.venv/bin/python scripts/profile-simulation.py --steps 100
.venv/bin/python scripts/benchmark-batches.py
```

Training remains on the Studio. CPU tests can run elsewhere, but passing tests or rendering a preview does not establish learned outdoor flight. Preserve old checkpoint contracts and compare new policies on held-out scenes.

- [Baseline model and data contract](docs/BASELINE.md)
- [Original experiment plan](FIRST_EXPERIMENT.md)
- [Historical baseline report](RUN_REPORT.md)
- [Measured performance and next optimizations](docs/PERFORMANCE.md)
- [Existing MPS training benchmarks](PERFORMANCE_RESULTS.md)
- [Dashboard metrics schema](METRICS.md)

The simulator dependency is pinned to [gym-pybullet-drones commit a8c238c](https://github.com/learnsyslab/gym-pybullet-drones/tree/a8c238c21c7586ee1735bafb358a4d5637402f14). Third-party components retain their own licenses. GitHub commits, pushes and PRs for this project use the GitHub plugin.
