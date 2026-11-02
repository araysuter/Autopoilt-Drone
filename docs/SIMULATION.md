# Three outdoor simulation environments

`drone_nav.outdoor_env.OutdoorDroneEnv` provides real PyBullet dynamics and the existing DSLPIDControl motor controller in three seeded procedural worlds. The original wall benchmark remains the default environment; its saved student has not been trained or validated in the outdoor worlds.

- `grove`: irregular rows of trees, poles and boxes with staggered gaps.
- `yard`: alternating box clusters and peripheral poles.
- `slalom`: broad barrier pairs with alternating gate openings.

Each world spans 20 by 14 meters, starts at (1, 0, 1) m, and ends at (19, 0, 1) m. Altitude must stay within 0.5–1.5 m. Static collision bodies match obstacle geometry: boxes, cylindrical trunks/poles and elevated spherical tree canopies. Canopies remain above the valid flight band. Start/goal state, contact checks, 240 Hz physics, 20 Hz commands and the forward RGB camera are live simulator outputs. The observation/action contract remains four 96×96 RGB frames, 13 state values and world vx/vy/vz plus yaw-rate commands. The environment adds no privileged scene data to observations.

## Run a physical expert evaluation

Use the project's installed Python environment on the Mac Studio:

```sh
python -m drone_nav.outdoor_env --family grove --episodes 3 --first-seed 1000 --max-steps 1200 --output outputs/grove-physics.json
python -m drone_nav.outdoor_env --family yard --episodes 3 --first-seed 2000 --max-steps 1200 --output outputs/yard-physics.json
python -m drone_nav.outdoor_env --family slalom --episodes 3 --first-seed 3000 --max-steps 1200 --output outputs/slalom-physics.json
```

JSON reports actual success, contacts, bounds, altitude, steps and simulation time. Choose new output paths. The privileged teacher plans with eight-neighbor A* at 0.25 m grid resolution, using exact segment checks against obstacle XY boxes inflated by 0.4 m. Circular footprints are conservatively boxed; edge contact counts as collision. The path is simplified by line of sight, and a low-speed feedback controller tracks visible waypoints through the physical PID and motors. The current-position visibility check uses 0.3 m inflation. If no stored route waypoint is visible with that margin, the teacher commands zero horizontal velocity and altitude hold instead of pointing through obstacles at the goal. This is a braking fallback, not a complete recovery planner or a guarantee against collisions with arbitrary incoming momentum. Geometry planning alone does not establish dynamic feasibility; physical rollout results are reported separately.

## Preview or export a scene

```sh
python -m drone_nav.scenes --family grove --seed 42 --output outputs/grove-42.json
python -m drone_nav.scenes --family yard --seed 42 --output outputs/yard-42.png
python -m drone_nav.scenes --family slalom --seed 42 --seconds 10 --output outputs/slalom-42.mp4
```

Scene JSON needs only Python's standard library. Images use the existing PyBullet, NumPy and Pillow dependencies. MP4 additionally needs `pip install -r requirements-video.txt`. Rendering uses PyBullet DIRECT and TinyRenderer without a window, GPU or downloaded assets, including headless macOS. Media includes a JSON sidecar with scene geometry, route and limitations. Same family and seed reproduce the geometry and geometric route; use disjoint seed ranges for collected training and evaluation data.

The scene preview's gold ground trail and blue marker are illustrative kinematic animation at 1 m altitude. **That preview is not a physical rollout or learned-policy demonstration.** The physical environment is provided separately as described above. Neither path implements MobileNet or demonstrates existing student generalization.

## Limits and validation

Tests cover deterministic distinct scene families, exact clearance checks, blocked layouts, JSON metadata, and physical expert completion for seeds 1000 and 1001 in each family. Those six fixed seeds are regression checks, not a held-out generalization study. Static geometry has no wind, textured assets, terrain, moving obstacles or calibrated real-drone aerodynamic model. Outdoor bodies and rendering are intentionally simple and run without downloading large assets.

Training integration must collect fresh expert/DAgger rollouts and train a new student, retain disjoint scene seeds, and report teacher tracking and learned-policy evaluation separately. Wall-benchmark checkpoint scores provide no evidence of outdoor performance. None of these environments establishes real-hardware readiness.

## Collect, train and evaluate across families

`python -m drone_nav collect` and `evaluate` accept `--environment wall|grove|yard|slalom|mixed`. Mixed cycles families deterministically by seed modulo three. JSON records preserve family/version; the model receives only images and state. The experiment runner forwards the setting to every collection and evaluation phase.

On the Studio, `DRONE_ENVIRONMENT=mixed DRONE_BATCH_SIZE=512 bash scripts/studio-start.sh train` starts a fresh capped imitation experiment using all three families. The saved wall checkpoint is not implicitly promoted to an outdoor result. Keep validation and final-test seeds separate from training, and assess each family's outcomes as well as overall success.
