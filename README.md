# Autopoilt Drone

Simulator-first visual waypoint navigation, developed and trained on the Mac Studio. Code lives in this private GitHub repository; checkpoints and datasets stay on Studio/NAS storage. The browser dashboard reads training results over Tailscale.

## What works today

| Component | Current implementation |
| --- | --- |
| Flight simulation | Python interface to PyBullet native physics and CPU camera rendering; 240 Hz physics/PID |
| Trained baseline | 80,428-parameter CNN, four 96×96 RGB frames plus 13 state values, 20 Hz velocity/yaw-rate output |
| New outdoor scenes | Seeded trees, poles, boxes and gaps with geometric routes and PNG/MP4 previews |
| Training | PyTorch MPS on the Mac Studio; imitation learning, checkpoints and NAS copies |
| Local dashboard | Read-only Python HTTP server, run/epoch/loss/evaluation views, Tailscale-only launch option |
| Optional cloud dashboard | Existing owner-private Sites dashboard source in `dashboard/` |
| Optional off-site backup | Selected completed-run artifacts to an existing private Hugging Face bucket |

**The outdoor previews are expert-planned geometry previews, not learned flights.** The current trained model still uses the simple wall environment. The proposed MobileNetV3 planner, 10–20 Hz planning / 80 Hz tracking split, richer physical training environment and fisheye experiments are the next phase, not implemented capabilities.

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

Training uses a new run id, explicit MPS, a required mounted NAS and a four-hour soft cap. It may finish much sooner. This launch trains the **existing wall baseline**, not the proposed MobileNet/outdoor model. [Studio operations](docs/STUDIO.md) explains tmux, logs, stopping, checkpointing and stage resume.

## Explore richer scenes

```bash
.venv/bin/python -m drone_nav.scenes --seed 42 --output outputs/outdoor-42.png
.venv/bin/python -m drone_nav.scenes --seed 43 --output outputs/outdoor-43.json
```

For optional videos install `requirements-video.txt` on the Studio and use an `.mp4` output. [Scene documentation](docs/SIMULATION.md) explains geometry, clearance, reproducibility and the remaining physics/training integration. The simulator is not Unreal Engine or browser JavaScript. HTML/JavaScript displays metrics; PyBullet runs the simulation on the Studio.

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
```

Training remains on the Studio. CPU tests can run elsewhere, but passing tests or rendering a preview does not establish learned outdoor flight. Preserve old checkpoint contracts and compare new policies on held-out scenes.

- [Baseline model and data contract](docs/BASELINE.md)
- [Original experiment plan](FIRST_EXPERIMENT.md)
- [Historical baseline report](RUN_REPORT.md)
- [Measured performance and next optimizations](docs/PERFORMANCE.md)
- [Existing MPS training benchmarks](PERFORMANCE_RESULTS.md)
- [Dashboard metrics schema](METRICS.md)

The simulator dependency is pinned to [gym-pybullet-drones commit a8c238c](https://github.com/learnsyslab/gym-pybullet-drones/tree/a8c238c21c7586ee1735bafb358a4d5637402f14). Third-party components retain their own licenses. GitHub commits, pushes and PRs for this project use the GitHub plugin.
