# Autopoilt Drone

[Open the classroom flight simulator](flight_demo/README.md) for setup and launch commands.

This repository contains the simulator, data collection and replay tools, policy training, autonomous flight evaluation, dashboards, tests and experiment runbooks for visual drone navigation.

[Camera-depth training and longer courses](docs/CAMERA_DEPTH_CURRICULUM.md)

## Simulator navigation results, December 1

On 20 matched development layouts, direct RGB/Stella recurrent PPO finished 0/20 full courses (15 collisions, three exits and two timeouts). Range-assisted PPO finished 20/20 with an ideal simulated panoramic range sensor and a conventional local planner. The conventional planner also finished 20/20 from the original launches. The direct policy used RGB224, a live Stella map96 and 19 telemetry values, including goal-relative features from ideal simulator GPS. On the original launches, a planner using depth predicted from one forward RGB camera held 16/20 goals. It used simulator position and heading to combine successive views. The same planner held 20/20 with exact forward depth. These results cover simulator development flights. [Camera and depth results](docs/CAMERA_ONLY_NAVIGATION.md) · [Experiment and reporting guide](experiments/reward100k/README.md)

The private December 1 releases contain the eligible training material, the camera report and its diagnostic receipts, and the cycle-6 range-assisted checkpoint. That checkpoint also held the goal on all 20 original full-course development launches in its separate 60-second publication evaluation. [Training release](https://huggingface.co/datasets/araysuter/Drone-Approved363-VisualSLAM/blob/b0953cbd908413773c7c796957d1f17040f61faa/datasets/reward-v31-dec01/README.md) · [Camera report and diagnostics](https://huggingface.co/datasets/araysuter/Drone-Approved363-VisualSLAM/blob/b21b1589e8eb9f38b6b4f8eba5895e1052eea42e/diagnostics/navigation-dec01/README.md) · [Cycle-6 checkpoint and route plot](https://huggingface.co/araysuter/Drone-Recovery96-LeViT256/blob/41e3e3e550fd913d28b8d414ce2406d70c009fac/experiments/dec01-range-ppo-cycle-006/README.md)

## Studio imitation campaign

The [improved imitation campaign](docs/ACTIVE_TRAINING_CAMPAIGN.md) adds learner-visited correction states, a fresh map encoder and physical checkpoint selection. The policy uses 224 × 224 camera images, three 96 × 96 Stella map channels and 19 telemetry values per control step. The policy starts from the Recovery96 checkpoint that scored 60.25 with its historical inputs. Before training with the new inputs, that checkpoint scored 2.90 across 60 development flights. Each fifth training epoch queues another closed-loop evaluation. The Studio imitation learner uses PyTorch MPS. The shortened campaign configuration and its selection horizon are documented in the campaign runbook. [Unified run and preflight instructions](docs/SIMULATOR_GPS_RUN.md#unified-150-epoch-simulator-run)

| Location | Contents |
| --- | --- |
| `drone_nav/` | Simulator environments, teacher data, SLAM observations, policies, training and flight scoring |
| `native/` | Stella bridge, goal estimator and OpenVINS replay sources |
| `scripts/`, `dashboard/` | Campaign launchers, data and model publication tools, and dashboard code |
| `tests/`, `docs/` | Regression tests, runbooks and dated experiment records |
| Private Hugging Face dataset | Approved recordings, correction flights, GPS features, rebuilt maps and restore manifest. [Pinned dataset snapshot](https://huggingface.co/datasets/araysuter/Drone-Approved363-VisualSLAM/blob/f8e3a8ce64524b0f2321df0c39d5313c84d6dfc7/datasets/unified150-dense19-v1/README.md) |
| Private Hugging Face model | Selected parent weights, model card, evaluation evidence and route plot. [Pinned model revision](https://huggingface.co/araysuter/Drone-Recovery96-LeViT256/tree/6c78aa9c486c9056ce2684d5b69e07c083c86796) |

## Earlier CNN and MobileNet experiments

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

See [MobileNet planner operations](docs/MOBILENET.md) for the MobileNet dataset, training and checkpoint contract.

## Run the original CNN baseline on the Mac Studio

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

## Earlier baseline storage and backups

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
