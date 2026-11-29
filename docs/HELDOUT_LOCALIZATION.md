# Simulator localization and policy inputs

The November 29 audit used full recorded teacher flights and the frozen production Stella map profile. Ground truth stayed in the offline scorer. Each map's first tracked orientation fixed the rotation into simulator coordinates. Positive scale and translation were fitted from the first two seconds of that map, requiring at least three tracked poses and 0.10 m of reference displacement. The transform was then frozen and evaluated on later tracked poses of the same map. A new map earned its own calibration. Scaled camera XYZ and full 3D camera orientation errors are frame-weighted. The calibration uses simulator truth and is unavailable to a policy.

| First four sorted full baselines | Exposures | Tracked | Held-out poses scored | Camera position RMSE | Camera orientation RMSE |
| --- | ---: | ---: | ---: | ---: | ---: |
| Validation | 3,968 | 2,795 | 2,635 | 6.26 m | 28.54° |
| Development | 3,909 | 2,564 | 2,429 | 6.51 m | 35.87° |

One development route tracked only 15 frames, all in map generation 3, leaving zero held-out poses. The seven scored map scales ranged from 0.971 to 4.227 m per arbitrary map unit. In a separate targeted check of the six validation recordings with the longest post-initialization loss, all six had a loss interval (3.75–34.40 s). Four subsequently produced a different tracked map; one jumped from generation 0 to 2. The remaining two never supplied a scoreable held-out pose. These six targeted recordings characterize recovery and do not estimate the frequency of map resets.

Run `python -m drone_nav.heldout_stella_pose path/to/qa.npz ...` for route-level exposure, coverage, calibrated scale, pose error, loss, and excluded-lineage counts. The input format is the frozen goalhold collection's camera pose, map lineage, camera timestamps and simulator physics trace.

## OpenVINS policy features

The four predeclared validation baselines used 448×448 monocular imagery at 20 Hz, 240 Hz synthetic IMU, and a causal floor observer. Replaying their actual estimator outputs yielded 3,779 VIO and 189 floor bootstrap exposures. All 3,968 generated finite 19-channel policy vectors. Terminal goal-vector errors were 0.98, 2.20, 6.22 and 1.36 m. **Zero of four passed the 0.22 m terminal requirement.** These results qualify neither a training substitution nor closed-loop flight.

`OpenVinsPolicyStream.update` consumes one exposure's actual pose and IMU, retaining the eight IMU/attitude slots. Goal XYZ and range come from the launch-anchored metric observer. Horizontal speed and signed closing/lateral speeds come from one-step backward differences in estimated observer positions. The four history slots use at most five prior intervals. Startup, source changes and map changes reset the differencing window. During a loss, geometry slots are zero and the separate availability mask is false. Replaying another policy's recorded trajectory as live sensor input is invalid.

For each offline recording, supply `sensors.npz` (exposure times and camera extrinsic), `poses.csv` (native OpenVINS timestamped results), `ground.npz` (synchronized floor bootstrap), `imu.npz` (archived state13 and timestamps), and `mission.json` (the three launch-command coordinates). The converter copies only the eight inertial/attitude slots from state13. Use the native replay instructions to generate OpenVINS outputs from the matching 240 Hz simulator capture.

```sh
python -m drone_nav.openvins_policy_stream RECORDING diagnostic.npz --purpose diagnostic
python -m drone_nav.openvins_goal_qualification VALIDATION_ROOT
python -m drone_nav.openvins_policy_stream TRAIN_RECORDING train-features.npz \
  --purpose training --validation-root VALIDATION_ROOT --split-manifest TRAIN_MANIFEST
```

Qualification additionally reads the scoring truth and capture metadata for the four named validation routes. The training export requires the gate, complete availability and a source-matched training manifest. The current mapper fails the terminal gate. Diagnostic files carry a separate purpose label and the `sim-openvins-floor-goal-dense19-v1` contract. The GPS campaign keeps its existing inputs.
