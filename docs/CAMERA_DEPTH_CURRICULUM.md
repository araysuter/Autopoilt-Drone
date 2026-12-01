# Camera depth and longer simulator courses

The steering policy and the depth estimator use the same camera exposure for different jobs. Preserve the complete view for the policy. Apply the camera calibration and any centre crop inside the depth branch. A crop changes the view's focal length in pixels and its principal point. Project each predicted range using the calibration of the image the estimator actually received.

A depth sample describes where a surface appeared in one camera frame. The estimated motion of the camera allows the planner to place that sample with earlier observations. Monocular SLAM has an unknown distance scale, and a depth model can have a consistent error in metres. The two signals can share errors even when many frames are available. Keep the independent pose, scale and obstacle-distance measurements in the simulator qualification.

In 48 registered views from eight training layouts, the wide image plus its central depth crop reduced mean absolute range error from 1.089 m to 0.544 m on the same 933 near-obstacle bearings. Each true range was at most four metres. Of the 68 measurements with a true pole distance at or below one metre, 39 still crossed that one-metre threshold. Those 68 measurements came from three launches. [Matched-image probe](../experiments/reward100k/diagnostics/wide_center_probe.py)

The source used by the Studio run was also replayed on three teacher-driven training flights, using saved 20 Hz RGB and the 5 Hz depth update. The offline scorer compared the estimated vector to the goal with simulator truth on the same frames. All three sequences returned a location estimate at every check, yet errors accumulated on longer turns.

| Training layout | Valid estimates / checks | Goal-vector RMSE | Final goal-vector error |
| --- | ---: | ---: | ---: |
| Crate Yard | 286 / 286 | 0.97 m | 0.54 m |
| Alternating Gates | 279 / 279 | 1.79 m | 2.67 m |
| Wide Slalom | 288 / 288 | 4.13 m | 6.41 m |

These 56–58 second recordings measure the observer on teacher-directed motion. Separate autonomous flights determine whether the learned controller reaches the goal. [Paired pose scorer](../experiments/reward100k/diagnostics/camera_pose_score.py)

## Restore the previous experiment inputs

Use a locally authenticated Hugging Face client for the private repositories. The files below identify the historical range-controller checkpoint, fixed visual depth estimator and original training cohort. Archived development and reserved routes belong to evaluation.

| Asset | Revision and path | SHA-256 |
| --- | --- | --- |
| Six-cycle range-assisted PPO checkpoint | `araysuter/Drone-Recovery96-LeViT256@41e3e3e550fd913d28b8d414ce2406d70c009fac`, `experiments/dec01-range-ppo-cycle-006/epoch-006.pt` | `fe59d183d54f7e845e978c1c9a97ff71fe2ad0727073787254cccfc31c30ee68` |
| Metric indoor depth estimator | `depth-anything/Depth-Anything-V2-Metric-Indoor-Small-hf@8078d68a9c75a972131914f6afd0c1723be0da7f`, `model.safetensors`; use the processor and config from the same revision | `e990eb82fbf11b05b7813261196a2b841bdcf5a05f64396724a8987fa90504a3` |
| Setback training routes | `araysuter/Drone-Approved363-VisualSLAM@b0953cbd908413773c7c796957d1f17040f61faa`, `datasets/reward-v31-dec01/train/routes-setback.json` | `ff42213303f57273b0d762039291e417e8220fed9fdc557d15a93a82ccc34769` |

The parent controller reached and held the goal on 20 of 20 original development layouts with simulator-provided ranges. The previous wide-camera depth experiment held 16 of 20 with simulator-provided position and heading. Keep those two comparisons separately identifiable when assessing the new inputs. [Parent model release](https://huggingface.co/araysuter/Drone-Recovery96-LeViT256/blob/41e3e3e550fd913d28b8d414ce2406d70c009fac/experiments/dec01-range-ppo-cycle-006/README.md) · [Original camera evidence](CAMERA_ONLY_NAVIGATION.md)

## Studio runtime

Use the working simulator and native Stella bridge. The qualified Studio environment uses Python 3.10.22, PyTorch 2.8.0, torchvision 0.23.0 and NumPy 2.2.6. The pinned depth library needs a different version of the Hugging Face client from the older LeViT installation. Put the depth dependencies in a separate directory so each experiment can select its own versions. The example assumes `RUN_ROOT` names a new experiment directory and `PYTHON` names the existing simulator interpreter. Run it from the repository root.

```sh
"$PYTHON" -m pip install --no-deps --target "$RUN_ROOT/deps" -r requirements-camera-depth-overlay.txt
export PYTHONPATH="$RUN_ROOT/deps:$PWD:$PWD/experiments/reward100k${PYTHONPATH:+:$PYTHONPATH}"
export PYTORCH_ENABLE_MPS_FALLBACK=0
"$PYTHON" -m experiments.reward100k.long_courses --output "$RUN_ROOT/courses"
```

The catalog generator writes deterministic training, development and reserved manifests, plus a geometric audit. The original 20 development launches remain the qualification suite. The heat-map reward sees route progress, clearance and the actual terminal outcome inside the simulator scorer. The controller gets estimated depth, pose and motion from its own exposures along with the mission target and inertial readings.

The two course families contain **60 training, 16 development and 16 reserved layouts**. Their reference paths cover roughly 47–75 metres. The privileged geometry-based teacher reached a stopped goal in all 60 training and all 16 development layouts. It used a 250-second simulation limit. These flights establish feasibility for the generated references. The 16 reserved layouts received geometry checks only. [Teacher flight qualification](../experiments/reward100k/diagnostics/long_course_qc.py) · [Conditional reward heat map](../experiments/reward100k/diagnostics/long_course_reward_map.py)

The long-run launcher requires absolute paths in `PYTHON`, `INITIALIZER`, `CAMERA_WEIGHTS`, `ROUTES`, `ADVANCED_ROUTES`, `STELLA_BRIDGE`, `STELLA_VOCABULARY` and `RUN_DIR`. Use the generated `courses/train.json` for `ADVANCED_ROUTES` and the historical setback training routes for `ROUTES`. Launch in a persistent Studio terminal with the depth overlay enabled.

The December 1 `long-01` run started at 5:51 p.m. Eastern with experiment ID `d1a4e955ebabbb3a7449e41941b636718c164bf90f87ee6f9c11185f8d75bdce`. Its harder-course training manifest has SHA-256 `6ea1b42930b3afee7a646d0e8ff3cf521844bc3ac1920a33438fd87d33f5b24a`. A fresh catalog build from the published generator reproduced those bytes.

```sh
bash experiments/reward100k/run_camera_ppo_studio.sh
```

The launcher budgets ten wall-clock hours and up to 2.5 million fresh transitions. Four simulated flights each supply 128 control steps per full rollout, followed by two PPO passes. The visual backbone and depth estimator stay frozen. The learned controller can correct each planner command by up to 10% of that axis's full scale. PPO suppresses actor updates for actions the observer had to override. Checkpoints are saved at cycle 1, every 20 cycles and on completion. `status.json` and `cycles.jsonl` record training progress. For an interrupted run, repeat the command with `--resume` using the same input files, code and output directory. This restores the last saved optimizer and learner state. Simulated flights and recurrent histories start fresh. Downtime counts against the wall-clock budget.

## Physical checkpoint evaluations

The separate evaluator reads the first immutable Studio checkpoint, then the newest available checkpoint after each completed comparison. Its loop runs independently of optimizer updates. It verifies the weight digest, observation code, depth snapshot and Stella configuration before flying. Each checkpoint gets twenty original full-course development launches. The evaluator commands the deterministic recurrent policy, records each physical outcome and returns a receipt tied to the checkpoint hash to the trainer. The evaluator can run on the Ubuntu GPU. Use an SSH host alias with trusted host keys and existing read/write access to the selected run directory.

```sh
"$PYTHON" experiments/reward100k/camera_ppo_watch.py \
  --host "$TRAINER_ALIAS" --run "$ABSOLUTE_STUDIO_RUN" --output "$LOCAL_EVALUATIONS" \
  --depth-weights "$DEPTH_SNAPSHOT" --bridge "$STELLA_BRIDGE" --vocabulary "$STELLA_VOCAB" \
  --device cuda --workers 2
```

The harder-course gate checks all 20 registered original launch IDs and seeds, the exact checkpoint hash, a 180-second cap and 20 physical stopped-goal holds. Every launch must finish within 0.22 m of the goal at a horizontal speed below 0.08 m/s for at least 20 consecutive control steps. When that receipt arrives, qualifying full and suffix training streams alternate historical and longer generated routes at episode boundaries. The original evaluation trajectories remain separate from the learner.
