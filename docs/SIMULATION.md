# Outdoor scene preview

The existing `VisualDroneEnv` remains the small wall benchmark used by the saved student. `drone_nav.scenes` is a separate procedural outdoor scene generator and geometric planner. It does not alter checkpoints, observation shapes, camera processing, actions or training.

```sh
python -m drone_nav.scenes --seed 42 --output outputs/outdoor-42.json
python -m drone_nav.scenes --seed 42 --output outputs/outdoor-42.png
python -m drone_nav.scenes --seed 42 --seconds 10 --output outputs/outdoor-42.mp4
```

JSON needs only Python's standard library. Images use the existing PyBullet, NumPy and Pillow dependencies. MP4 additionally needs `pip install -r requirements-video.txt`. Rendering uses PyBullet DIRECT and TinyRenderer without a window, GPU or downloaded assets; it works headlessly on macOS. Choose new output paths. Media includes a JSON sidecar with the scene, route and limitations.

Scenes span 20 by 14 meters, with seeded rows of trees, poles and boxes and staggered gaps. The planner uses eight-neighbor A* at 0.25 m grid resolution, exact segment checks against obstacle XY boxes inflated by 0.4 m by default, and line-of-sight simplification. Circle footprints are conservatively boxed; edge contact counts as collision. The same seed reproduces geometry and route. Clearance combines drone radius and desired margin; it is not calibrated for a particular airframe.

The gold ground trail is the planned path; the blue sphere moves along it at 1 m altitude. This is an illustrative kinematic route preview, **not a physics rollout, trained-policy demonstration or MobileNet implementation**. Visual bodies have no collision shapes: safety checks come from the exported geometry and planner. Decorative tree canopies stay above the fixed flight plane. There is no wind, terrain, moving obstacle, acceleration constraint or rotor dynamics; sharp corners are not flight-feasible commands.

For future training integration, construct matching collision bodies in a new environment, keep the 4-frame RGB / 13-state / 4-action interface explicit, and collect new expert rollouts through the existing PID dynamics. Validate body clearances, camera observations, expert tracking and disjoint training/evaluation seeds before training or evaluating a new student. Existing wall-benchmark scores and checkpoints provide no evidence of performance in these scenes.
