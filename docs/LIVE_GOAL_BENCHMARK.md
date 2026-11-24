# Live goal input and localization benchmark

The simulator can give the policy a remaining goal in its current heading frame. The RGB image and three-channel Stella raster still enter their respective encoders. The goal slots give forward, left and up displacement in metres. A negative forward component means the goal is behind the drone. The policy also receives Euclidean range and an availability flag. For an 18 m straight mission, a 10 m advance and half-turn should yield approximately −8 m forward and 8 m range.

## Simulator observation

Use `--dataset-contract catalog-stella-goalhold-ground-goal-v4` with `python -m drone_nav.real_slam_training` to select this observation for a new run. Install the optional Python frontend from `requirements-live-goal.txt`. The wrapper loads the optimized Rust shared library in-process. Build it with the following command and set `GOAL_ESTIMATOR_LIBRARY` to its absolute release library path, or allow the wrapper to build it once on first use with Cargo.

```sh
cargo build --locked --release --manifest-path native/goal_estimator/Cargo.toml --target-dir .runtime/goal-estimator-target
```

Each simulated flight starts with a mission command in launch coordinates. The metric scale prior uses the commissioned target altitude, the launch command's vertical offset and the elevation of the level textured floor. The calibrated camera mount and observed tilt project tracked floor features onto that plane. The visual frontend then estimates changes in height and heading as the drone moves. Concurrent floor motion can register a Stella map's scale and axes. The Rust component checks agreement, handles map resets, and transforms the remaining goal into the current heading frame. Traces identify `stella-metric`, `ground-only`, and `unavailable`. Missing coordinates and range use zero with the availability flag cleared. Availability describes tracking and carries no terminal accuracy guarantee.

Both archive preparation and live evaluation process the same pre-action 448 × 448 exposure, mission/IMU sample and available Stella pose. Only the scalar result needs to be retained when reusing the original dataset. The original model, old checkpoints and their historical observations remain available for comparison. Simulator world pose enters offline scoring after the estimate is produced.

## Comparing backends on the same camera stream

Two full training routes (Orchard Rows and Staggered Poles) used the original 448 × 448 JPEGs at 20 Hz. OpenVINS and ORB-SLAM3 additionally received a noisy 240 Hz IMU synthesized from the original simulator physics ticks, aligned to each exposure. OpenVINS failed to initialize on both when given only the original 20 Hz policy IMU. All measurements below used one paced stream on the Mac Studio.

| Backend | Orchard tracked frames | Staggered tracked frames | First pose, seconds (Orchard / Staggered) | p95 update time, ms (Orchard / Staggered) |
| --- | ---: | ---: | ---: | ---: |
| Stella monocular | 555 / 1,011 | 702 / 973 | 22.80 / 13.55 | 4.42 / 4.36 |
| OpenVINS monocular + IMU | 846 / 1,011 | 926 / 973 | 8.25 / 2.35 | 3.61 / 3.50 |
| ORB-SLAM3 monocular + IMU | 961 / 1,011 | 65 / 973 | 2.50 / 26.40 | 5.75 / 26.57 |

OpenVINS was the fastest in these measurements and had the most consistent coverage. It provides local visual-inertial odometry. Stella provided the smallest fitted translation error on its tracked portions. On the shared Stella/OpenVINS frames, their respective 1-second translation RMSEs were 0.072 / 0.085 m on Orchard and 0.045 / 0.103 m on Staggered. Scoring fitted Stella's arbitrary scale separately for each map lineage. That retrospective fit cannot supply goal coordinates during a flight. The update timers also cover different stages of image decoding. All three missed some 50 ms deadlines during paced playback. This benchmark does not establish four-stream throughput on an Orin Nano. [OpenVINS documentation](https://docs.openvins.com/) · [ORB-SLAM3 paper](https://arxiv.org/abs/2007.11898) · [Stella documentation](https://stella-cv.readthedocs.io/)

## Does that pose locate the goal?

The floor-aided Stella observation had terminal goal-vector errors of 1.92 m and 2.60 m on the two training routes. It produced 228 `stella-metric` fixes on the second route. OpenVINS anchored at its first fix using contemporaneous floor odometry had terminal position errors of 1.09 m and 2.93 m. The teacher actually ended within a centimetre of the target in both cases. A recently initialized local map still needs a trustworthy link to the mission launch frame.

In a separate replay, the first eight baseline validation routes were chosen by route ID. The floor-aided observation was available on 4,022 of 8,165 exposures (49.3%). It survived to the final exposure on one of the eight, with a 2.08 m goal-vector error. On the first eight near-goal overshoot validation routes it was available on 461 of 690 exposures (66.8%). Five retained a terminal estimate, with a median error of 0.09 m across those five. These are estimator results on recorded teacher flights. They measure neither policy success nor improvement in the flight index.

A further OpenVINS check used the first four validation baselines with identical settings and a causal floor anchor. All four initialized and the combination covered all 3,968 exposures. Terminal goal-vector errors by route were 0.98, 2.20, 6.23 and 1.36 m. Continuous tracking improved availability but still left metre-scale errors at the target.

For full routes, treat the current feature as coarse directional guidance. The 0.22 m stopping radius needs substantially better terminal coverage and accuracy. OpenVINS is a candidate for a stationary, launch-aligned initialization test with high-rate IMU. The camera, Stella raster and floor-aided input can already be tested together on the simulator. Do not select a new champion from localization error alone.

## Reproduction

Use `python -m drone_nav.goal_feature_audit MANIFEST CATALOG --backend ground --scenario baseline --limit 8` to score the actual model input. Repeat with `--scenario near-goal-overshoot`. It checks archive checksums, uses the physics pose from before each action for scoring and reports unavailable terminal estimates separately.

Use `python -m drone_nav.vio_capture EPISODE CAPTURE --imu-mode physics-240hz` to export aligned camera and synthetic IMU streams with scoring truth in a separate file. The OpenVINS replay instructions are in [the native runner guide](../native/openvins_replay/README.md). Use `python -m drone_nav.vio_replay_benchmark --help` for Stella replay, timestamped pose import and shared-frame scoring. Use `python -m drone_nav.metric_vio_goal_replay --help` for the launch-anchored OpenVINS comparison.
