# Simulator stress diagnostics

Keep the raw learned-policy results from the established evaluator. Run the following diagnostics with the same checkpoint and cases in independent simulator instances. Record the checkpoint digest, case descriptors, evaluation split, native mapper identity, camera dimensions and source revision in the containing run receipt. Use independent actor state and mapper instances on every attempt. Keep any traces in ignored runtime storage.

`drone_nav.simulator_stress_diagnostics` provides two programmatic entry points. Use the usual `Full60Env` factory with the registered camera size and per-scenario horizon, the frozen policy's freshly initialized per-flight actor, the existing Stella factory and the same state/map options passed to `real_slam_evaluation.fly`. The guard is the same run-deadline check used by the regular evaluator. Each entry point owns and closes its environments.

- `appearance_flights(case, act_factory=..., env_factory=..., slam_factory=..., guard=..., options=...)` runs the unmodified camera and three fixed-seed camera appearance changes. Each seed sets a per-flight exposure multiplier, contrast, and independent RGB gains. The same perturbed exposure reaches the Stella tracker and the resized policy input. Geometry, physical launch state and goal are checked against the control. Scenario, camera timestamps, horizon, dynamics and learner are paired. The three shifts measure camera response sensitivity. Testing material textures, light positions, shadows, or camera noise would require additional registered conditions.
- `supervisor_flight(case, act, env_factory=..., slam_factory=..., guard=..., options=...)` runs the actor and aborts before its first blocked action. The simulator geofence checks the current position and 0.35 s straight-line extrapolations of measured and commanded horizontal velocity against a 0.20 m inset. The altitude trigger checks present and linearly projected height against 0.60–1.40 m. The local obstacle trigger uses a Bullet surface gap of 0.18 m or less to a physical obstacle. Reports include the pre-action tick, position, blocked action and all simultaneous reasons when a gate fires. An intervention records an abort with no completed flight result. When all actions pass, the original outcome is available.

Report appearance outcome transitions with a denominator for each seed and distinguish missing or unfinished pairs. Include tracking-loss or map-lineage changes if they help explain transitions. For supervisor trials report the aborted count, first-gate reason counts, and the completed outcome breakdown. Compare against the independently completed raw policy runs. The obstacle query uses simulator state and collision geometry. The supervisor measures abort thresholds, with no claim about braking dynamics after intervention or practical safety outside the simulator.

## November 29 warm-start pilot

The transferred Dense19 policy at epoch zero ran on CPU with the native Stella mapper, with zero optimizer updates. Two development layouts each ran four unassisted camera conditions and one separate supervisor trial. The horizon was 120 controls (6 seconds) for every attempt.

| Development route and launch | Nominal tracked controls | Seed 291101 | Seed 291102 | Seed 291103 |
|---|---:|---:|---:|---:|
| Development 00, baseline | 74/120 | 80/120 | 57/120 | 84/120 |
| Development 10, near-goal overshoot | 104/120 | 87/120 | 87/120 | 74/120 |

All eight unassisted attempts reached the short time cap without a goal hold, contact, or arena exit. Both supervisor trials reached the same cap and neither intervened. The camera perturbations changed tracking availability in this pilot. The short horizon and two-layout sample leave full-course differences and supervisor effectiveness unmeasured.

## Future 3D simulator evaluation

Use a separate environment and checkpoint contract with a signed vertical velocity action and genuinely volumetric collision geometry. Before training, reserve 36 unique layouts in six scenario strata, with six layouts in each. Freeze layout geometry, launch conditions and evaluation appearance seeds in a versioned manifest.

| Stratum | Required feature |
|---|---|
| Horizontal control | Level target and level obstacle corridor |
| Ascent and descent | Elevated and lowered goals with free-space vertical transitions |
| Overhead obstruction | Low ceiling or overhang that rules out one vertical route |
| Raised obstruction | Suspended obstacle with a valid route beneath it |
| Narrow vertical passage | Stacked obstacles requiring entry at a specified height |
| Vertical disturbance | Registered initial upward or downward motion followed by a bounded recovery and 3D hold |

Verify unique geometry hashes and keep all variants of one geometry together when assigning splits. Use three frozen conditions per layout, comprising the nominal appearance and two registered appearance variants with contrasting exposure and material choices. That gives 108 attempted raw flights per frozen checkpoint. Run the exact simulator reference under the same geometry, initial state and limits as a separate feasibility check. Establish reference feasibility before opening the reserved learned-policy results. A reference failure remains visible with its original denominator.

Require the actor to reach the goal volume and hold for 20 consecutive controls at 20 Hz within a predeclared Euclidean radius of 0.22 m and translational speed below 0.08 m/s. Log precise contact, out-of-volume, timeout and successful hold separately. Record minimum signed obstacle clearance in metres, terminal 3D goal error, time to hold, and control/mapper misses. Use checks at the simulator physics rate to capture brief contacts between frames. Report both layout count and trial count, and use layout-level aggregation for the repeated appearance variants. Add a separate 3D supervisor trial only after the raw baseline, carrying a distinct report identifier, with bounds and collision-clearance checks in all three axes.
