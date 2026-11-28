# Simulator GPS goal experiment

For the current experiment, use the [unified 150-epoch recipe](#unified-150-epoch-simulator-run) and the [pinned dataset restore instructions](https://huggingface.co/datasets/araysuter/Drone-Approved363-VisualSLAM/blob/f8e3a8ce64524b0f2321df0c39d5313c84d6dfc7/datasets/unified150-dense19-v1/README.md).

## Earlier GPS experiments

At each 20 Hz exposure, the simulator supplies an ideal local position, heading and ground velocity. The target and vehicle share the same Cartesian frame. The observation contains remaining forward, left and up distances in current heading axes, horizontal ground speed and 3D range. The scale divisors are 4 m, 4 m, 2 m, 1 m/s and 4 m respectively. RGB, the three Stella raster channels, body specific force, roll, pitch and angular rates supply the remaining context. After passing the target the signed vector reverses. The simulator supplies heading independently of GPS.

Build the versioned observation files with `python -m drone_nav.prepare_gps_dataset --data COLLECTION --catalog CATALOG --corrections REPAIR_ROOT --output FRESH_DIRECTORY`. This streams original archive hashes and reads the pose at the camera exposure before the action. The output references the original RGB, maps, controls and splits by hash. The perturbation and intervention recordings use training layouts. The intervention prefix supplies recurrent history and receives zero imitation loss until expert takeover.

Run `python scripts/campaign/simulator-gps-run.py CONFIG --check` with the project on PYTHONPATH to verify the prepared inputs. The JSON config contains the dataset index and parent SHA-256 digests as `index_sha256` and `parent_sha256`. Its `inputs` dictionary specifies paths for `data`, `catalog`, `parent`, `gps_dataset`, `bridge`, `vocabulary`, `jitter_manifest` and `recovery_manifest`. Set `map_size` to 96 (default) or 224. Give each map size its own directory for the config and outputs. Passing `--start` explicitly launches the selected combined arm and the independent simulator flight evaluator there. On restart it resumes the last durable epoch and rechecks pending flight jobs. The learner uses the pinned 60.25 Recovery96 checkpoint, a fresh optimizer, all trainable layers and 50 epochs. Every fifth epoch is assessed over the registered 60 development flights and the separate training-route probes.

The experiment isolates goal localization error under ideal simulator telemetry. A held-out closed-loop flight measures whether the policy can choose a clear route and stop. Position noise, heading bias, latency and outages would require separate evidence.

For a matched training comparison, set `"cap_correction_replay": true` in a fresh run directory. Under this option, the trainer uses each available correction label at most once per epoch. Unused correction slots go to original routes. The epoch budget, learning-rate schedule, split boundaries and recurrent history handling match the original experiment. The option and the per-source sample counts appear in the training identity and epoch receipts.

Set `"goal_velocity": true` to test two additional signed observations. Closing velocity is positive when the drone moves toward the goal. Lateral velocity is positive when it moves left across the line to the goal. Both are horizontal speeds in metres per second. The learner and closed-loop evaluator calculate both at camera exposure. The launcher validates the pre-action physics archive and GPS observations for every episode. Each loader retains just two extra float32 values per observation. The v6 checkpoint records the sensor and model contract. The new projection starts with zero influence, so initial actions match the corresponding v5 warm start. To isolate the effect, compare with the v5 run at the same map size and correction sampling setting.

## Unified 150-epoch simulator run

Use a fresh directory for this single combined arm and its checkpoints. Add these settings to the config with the qualified input paths and hashes described above.

```json
{
  "epochs": 150,
  "map_size": 96,
  "goal_velocity": true,
  "goal_history": true,
  "dense_stella": true,
  "cap_correction_replay": true,
  "replay_workers": 8
}
```

At each 20 Hz camera exposure the policy receives a 224 × 224 RGB image, a three-channel 96 × 96 egocentric map and 19 numbers. Stella extracts denser ORB features from the 448 × 448 input with a feature node size of 400 and a two-second initialization anchor. Pooling preserves occupied cells for landmarks, visited keyframes and currently tracked landmarks.

| Numeric input | Count | Meaning |
| --- | ---: | --- |
| Goal position and motion | 5 | Remaining forward, left and up displacement in the current heading frame, horizontal ground speed and straight-line range |
| Inertial measurements | 8 | Three body-force components, roll, pitch and three angular rates |
| Signed velocity | 2 | Horizontal speed toward the goal and sideways across it |
| Recent change | 4 | Change per second in forward distance, left distance, ground speed and range over up to 0.25 seconds |

GPS-style inputs use ideal simulator pose, heading and velocity at the exposure. The recent-change inputs begin at zero and use only observations available before the next action. Both signed velocity and recent change enter through zero-initialized trainable projections. The warm start uses the flight-selected 60.25 Recovery96 weights. The optimizer starts fresh and every layer can update.

Run `--prepare-maps` for CPU-only dataset preparation. For a two-phase build, use `--prepare-original-maps` for the archived camera recordings, then `--prepare-maps` to reuse those receipts and finish the sixteen correction flights. Separate processes replay separate flights. Each result binds the camera archives, timestamps, route, mapper settings, native executable and vocabulary. Completed recordings survive a restart. An intermediate index covers the original routes. The complete index covers all 379 recordings.

Use `--check` to verify the final index and inputs, then `--start` when the Studio GPU is available. An explicit start during map preparation waits for the preparation lock. The learner uses batch size 2, sequences of 32 controls, a 150-epoch warmup/cosine schedule and a checkpoint after each epoch. Every fifth checkpoint enters a separate flight queue for the registered 60 development flights and the exact training-route probes. A restarted run resumes from the latest published epoch. Development and validation recordings stay outside optimization. To assess the result, compare full-course completions, collisions, exits and terminal error alongside the index at the same checkpoint.

### Evaluation before training

Set `PYTORCH_ENABLE_MPS_FALLBACK=0` for both checks below. They load the actual parent weights and use MPS inference with zero optimizer steps.

1. Run `python -m drone_nav.dense_warmstart_preflight --config CONFIG --output RUN_ROOT/warmstart-preflight --max-routes 20` to fly the 60 registered development cases with the initial policy. Set `DRONE_FULL60_WORKERS=3` to evaluate three independent simulator flights concurrently. Each flight uses a live mapper and writes a resumable trace. The complete collection gets its own epoch-zero index, which provides a baseline using the same input definitions as the new training run.
2. After the dense index is complete, run `python -m drone_nav.unified_dataset_preflight --config CONFIG --output RUN_ROOT/dataset-inference-preflight.json`. It reads four consecutive recorded observations from one flight in each dataset source. It checks that batched training-time inference and step-by-step inference agree on the same actions and recurrent state.

Pass the run directory as `--campaign-root` to the private read-only dashboard to display map preparation and all 30 scheduled checkpoint evaluations.
