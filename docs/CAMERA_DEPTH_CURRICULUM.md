# Camera depth and longer simulator courses

The steering policy and the depth estimator use the same camera exposure for different jobs. Preserve the complete view for the policy. Apply the camera calibration and any centre crop inside the depth branch. A crop changes the view's focal length in pixels and its principal point. Project each predicted range using the calibration of the image the estimator actually received.

A depth sample describes where a surface appeared in one camera frame. The estimated motion of the camera allows the planner to place that sample with earlier observations. Monocular SLAM has an unknown distance scale, and a depth model can have a consistent error in metres. The two signals can share errors even when many frames are available. Keep the independent pose, scale and obstacle-distance measurements in the simulator qualification.

In 48 registered views from eight training layouts, the wide image plus its central depth crop reduced mean absolute range error from 1.089 m to 0.544 m on the same 933 near-obstacle bearings. Each true range was at most four metres. Of the 68 measurements with a true pole distance at or below one metre, 39 still crossed that one-metre threshold. Those 68 measurements came from three launches. [Matched-image probe](../experiments/reward100k/diagnostics/wide_center_probe.py)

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
