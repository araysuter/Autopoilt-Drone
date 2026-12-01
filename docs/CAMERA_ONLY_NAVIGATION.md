# Navigating from one forward camera

The strongest simulator result came from giving a conventional planner distances to nearby obstacles. Its steering code builds a small map, chooses the next reachable point toward the goal, and updates the command as the drone moves. Each update uses the relative goal, heading and horizontal velocity. It can move sideways around an obstacle. The approved teacher route is used elsewhere for training and scoring.

## What the flight comparisons established

| Simulator controller | Full development flights that reached and held the goal | Conditions |
| --- | --- | --- |
| Direct learned steering from RGB, a Stella map and telemetry | 0 of 20 | 50 PPO cycles, adjusted launches, 90 s limit. Fifteen collisions, three exits and two timeouts. |
| Planner with an ideal 360° range sensor and a learned steering correction | 20 of 20 | Six PPO cycles, adjusted launches, 90 s limit. The learned correction was limited to 10% of each command's full scale. |
| Same geometric planner with an ideal 360° sensor, by itself | 20 of 20 | Original launches, 180 s limit. Each reading is the simulator's distance to the first surface along a horizontal ray. |
| Same geometric planner using a forward-facing simulated depth sensor | 20 of 20 | Original launches, 180 s limit. The drone turned at launch and remembered recent measurements. Median time to a hold was 46.4 s. |

The range-assisted controller and the planner alone also finished the same four adjusted courses with hold times within 0.2 s. This small matched check is the clearest evidence that the planner accounted for most of the improvement. These development layouts were reused across controllers. Reserved test layouts have a separate role. [Planner and sensor definitions](../experiments/reward100k/range_control.py) · [Experiment protocols](../experiments/reward100k/PPO_V3.md)

## What a single camera can contribute

One forward image contains color and texture. A pretrained indoor metric-depth model estimates a distance in metres for each visible pixel. In our RGB experiment, the controller samples these estimates at flight height. A turn at launch lets it see other directions. An 18-second memory combines these views using the simulator's position and heading. The planner then uses exactly the kind of obstacle distances it already understands. Stella also processes the images in this experiment, and its tracking status is recorded separately. [RGB experiment](../experiments/reward100k/fpv_depth_trial.py) · [Exact pretrained weights](https://huggingface.co/depth-anything/Depth-Anything-V2-Metric-Indoor-Small-hf/tree/8078d68a9c75a972131914f6afd0c1723be0da7f)

A single color image can make a close, narrow post resemble a larger, distant object. Thin edges can disappear when an image is resized. The official Depth Anything V2 indoor Small model is a good first candidate because it predicts metres, has 24.8 million parameters, and can be tested independently of steering. We use the model's numerical depth output. Its underlying Small checkpoint is released under Apache 2.0. [Authors' metric models](https://github.com/DepthAnything/Depth-Anything-V2/blob/main/metric_depth/README.md) · [Original indoor Small weights and license](https://huggingface.co/depth-anything/Depth-Anything-V2-Metric-Hypersim-Small)

We tested 48 same-pose views from eight separate training layouts against simulator distances. Among 933 visible bearings with a surface within four metres, mean absolute range error was 1.09 m. All 68 bearings that hit a pole within one metre were estimated to be beyond one metre. Those 68 rays came from just three launch images. At the centre of the Staggered Poles launch view the post was 0.89 m away, and the estimate was 2.25 m. This identifies a concrete perception error. The flight receipts alone cannot attribute an individual crash to it. [Same-pose measurement code](../experiments/reward100k/diagnostics/monocular_depth_benchmark.py)

Depth Anything 3 Metric Large is an alternative for an offline comparison. It explicitly relates predicted depth to the camera focal length, and its 350 million parameters make measured runtime important before considering it for a small computer. The flight and range results above apply to the tested Small model only. [DA3 Metric Large model card](https://huggingface.co/depth-anything/DA3METRIC-LARGE)

## Where SLAM fits

Stella estimates camera motion and tracks distinctive landmarks across frames. A blank part of its map can be an untextured wall or a region the camera has yet to see. Ordinary monocular SLAM also estimates geometry in units with unknown scale. Our held-out audit measured 6.51 m position RMSE across 2,429 scored development poses from four recordings after calibrating the scale with simulator truth. A separate camera-and-inertial prototype missed the 0.22 m terminal goal-vector target on each of four validation routes. [Our pose audit](HELDOUT_LOCALIZATION.md) · [Stella mapping documentation](https://stella-cv.readthedocs.io/en/stable/parameters.html)

Depth estimates and SLAM serve different parts of the same system. Depth supplies nearby surfaces. A qualified source of position and heading can line up observations as the camera moves and keep track of the goal. Princeton's MonoNav used this combination of predicted depth, camera poses and conventional planning. Its team also traced a collision to treating unseen space as free. [MonoNav experiments](https://natesimon.github.io/mononav/)

## Next simulator comparison

1. Keep the depth model frozen and log missed nearby obstacles, especially posts and gate edges. Mark which bearings were observed, and how long ago. Test these changes against the existing RGB planner with the same launches and goal signal.
2. Keep the best obstacle perception fixed and replace simulator pose with estimated pose. Measure map alignment and goal-vector error as well as full-course holds and collisions. Log tracking loss and recovery. This isolates the cost of estimating motion.
3. Freeze the choices on development layouts, then compare on reserved layouts. Measure depth and steering latency on the intended compute budget before extrapolating from workstation throughput.
