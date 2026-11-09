# SLAM32 failure audit — 2026-11-09

Read-only inspection of completed simulator evidence and source `40466e32895cc67ee0c3a804a7209ad553be5127`. No training, GPU/MPS inference, source mutation, checkpoint mutation, or process interruption was performed. Eight CPU simulator resets reproduced initial observations/expert labels; 13 existing mapper/environment tests passed on CPU. These are learned-policy failures in simulation, not real flight or an evaluation of visual SLAM.

## Findings that should guide the next run

**Observed obstacles are already being ignored at the first action.** A larger map can help planning context, but cannot by itself explain the earliest failures. On the epoch75 development baseline resets:

| Family | Expert normalized `[vx, vy, yaw]` at initial observation | Logged learner first action | Initial occupied map cells |
|---|---|---|---|
| offset_corridor | `[.458, -.837, -1]` | `[.943, -.047, -.112]` | 16; nearest forward occupied row at 1 m |
| staggered_poles | `[.313, -.902, -1]` | `[.904, -.145, -.341]` | 8; nearest forward occupied row at .75 m |
| orchard_rows | `[.929, -.218, -.431]` | `[.947, .031, .059]` | 3 |
| crate_yard | `[.914, .277, .551]` | `[.932, -.076, -.182]` | 7 |

The first action in the evaluation trace was produced at the initial observation, even though its saved position/time are **after** the transition. Teacher labels above were recomputed at the exact deterministic reset, before taking any action. The mismatch precedes accumulated odometry drift and the disturbance at step40. Occupied-row distances are map forward coordinates, not Euclidean obstacle clearance or guaranteed in-path obstacles.

**Successful expert data are very small and strongly skewed toward forward motion.** Training has 12,039 frames, 16 flights, eight distinct scene seeds, one seed per family, and approximately 602 seconds of expert experience at 20 Hz. Validation has 11,952 frames, 16 flights, eight different seeds. Each family has baseline and lateral-velocity versions of the same scene; these do not constitute 16 independent layouts. Only the first eight of the 20 available scene families are registered. There are no learner-generated recovery states, low-altitude disturbances, or heading-overshoot disturbances in this SLAM dataset.

Across training actions, 97.77% have normalized forward velocity above .8; 73.55% have absolute normalized yaw below .05, and 79.44% have absolute lateral velocity below .05. The median is approximately `[.9545, .000013, .000026]`. A persistent forward default therefore fits much of the dataset while failing decisive turns. This is evidence of imbalance, not proof that loss weighting alone will solve it.

**Extra epochs fit demonstrations without reliably improving navigation.** Train/validation MSE at epoch26 are `.001406/.010066`, epoch60 `.000434/.008362`, and epoch75 `.000099/.007663`. The epoch75 validation/train ratio is about 77. Validation is still expert-state action regression and cannot measure compounding learner-state errors. Development success across epochs30,35,40,45,50,55,60,65,70,75 is `1,0,0,0,0,0,1,0,0,0` of 16. These development cases have already been consumed for diagnosis and model selection; a new final evaluation needs fresh seeds.

## Recurring failure families

| Family | Repeated evidence from epochs30/60/75 |
|---|---|
| offset_corridor | Both variants collide in every inspected epoch, at 2.57–2.65 s near x=1.9 m. Baseline terminal actions retain forward velocity around .95 with almost zero yaw. |
| orchard_rows | Both variants collide in every inspected epoch near the second obstacle band, x=7.45–7.76 m, around 13 s, usually with forward action around .95 and yaw near zero. |
| staggered_poles | Initial sharp turn is substantially under-commanded. Disturbed epoch60/75 collide around 2.4–2.6 s; baseline can avoid the first obstacle yet collide later. |
| alternating_gates | Persistent collision or boundary exit. Epoch60/75 disturbed cases hit near x=7.59 m at 14.2–14.3 s despite commanding a turn by the terminal frame. |
| wide_slalom | Epoch60 baseline succeeds, but both epoch75 cases collide near x=9.89 m at about 19.8 s. A single success is not robust mastery. |
| central_islands | Both cases exit at epoch60/75; epoch75 exits x=20 with y=3.44/4.06 rather than converging to the goal. |
| crate_yard / paired_boulders | Collision and boundary-exit outcomes vary across epochs, with continued forward motion at many terminal frames. |

For an additional warning-time diagnostic, reconstructed scene AABB clearance in epoch75 offset_corridor first falls below .4 m at 1.9 s, before collision around 2.6 s; orchard cases cross that threshold at 12.45 s before collisions at 13.11/13.14 s. This is privileged retrospective geometry for diagnosis only. AABB clearance is conservative for cylindrical obstacles, and threshold crossing is not itself physical contact or an exact causal onset.

## Input, action, timing, and observability contracts

- Student input is RGB224, estimated local state13, and a binary occupied/free/visited map3x32. There is no route, live true goal vector, global position, obstacle list, or previous action. The mission goal is registered once in launch coordinates. A GRU512 persists through each flight.
- The map has .25 m cells, robot at `[16,16]`, forward toward decreasing rows and left toward decreasing columns. It exposes approximately 4 m ahead and 3.75 m behind from a persistent 64 m square launch-local grid. Its ideal rendered depth is limited to 8 m; unknown stays zero. Enlarging the crop does not create observations behind occlusions or extend depth range.
- Heading-frame action is normalized `[vx, vy, yaw_rate]`, scaled by `[.55 m/s, .55 m/s, .8 rad/s]`. Heading means yaw rotation only, not roll/pitch body axes. Horizontal velocity is converted to world coordinates once at action application and held for 12 physics ticks; the conventional controller holds 1 m altitude. Training and evaluation use this same adapter.
- Collector saves the current observation and current expert command before transition, with current/next timestamps. Loader requires 20 Hz contiguous timing. The evaluator instead stores the following position/time alongside the action; diagnostic consumers must respect that offset.
- Camera RGB/depth share a forward 90-degree view. Unprojection's positive-left convention, camera extrinsic correction, world-to-heading transform, and map raster axes are internally consistent in inspected code. Zero-time disturbance refresh preserves mapper/GRU memory. Existing geometry, rotation-invariance, no-live-goal, and mapper tests passed. No concrete sign, axis, or action-scale bug was established.
- The expert uses current exact world pose and a shortest visibility-graph route through **all** obstacle geometry to the goal, with .4 m clearance and padded corners. Its first command can depend on unseen geometry. The student only sees causal forward depth/history and noisy dead reckoning. Larger maps help retain observed context but cannot make globally informed labels fully observable. This mismatch is an architectural limitation; its quantitative contribution to each failure is not established.
- This is noisy velocity/IMU/altimeter dead reckoning plus ideal simulated depth, without visual odometry or loop closure. The low-level controller still uses ideal physical sensors. Success here would not establish hardware GPS-denied navigation.

## Practical next steps and collection gates

1. Collect many independent layouts per family with new scene seeds, including early turns, offsets/headings, obstacle approaches, goal stopping, and recovery states. Balance flight/chunk selection toward rare turns and hazards; retain original exposure accounting so long easy straight segments cannot dominate silently. Add learner-state expert correction only when the expert takeover is physically qualified.
2. Keep RGB/map/state/action contracts explicit and version the map96 dataset/model/trainer independently. Preserve old dataset/checkpoints. A 96-cell crop at .25 m provides roughly 12 m forward context, but new unseen cells remain unknown with the existing 8 m depth. Require matching camera/map/action orientation tests and trajectory rendering before large collection.
3. Resolve label observability: either train a causal exploration/local planner using only the permitted sensor history, or explicitly measure where the global teacher's choice depends on unseen geometry. Do not pass hidden routes or privileged maps into the student to make imitation appear easier.
4. Add causal evaluation traces containing **pre-action** state/map summaries, frame timestamp, learner action, estimated heading/velocity, post-action outcome, and optional separately labeled privileged diagnostics. Record first unsafe approach, action disagreement, goal overshoot, and physical controller response; retain per-family navigation/recovery results and fresh held-out seeds. Current position/action-only traces cannot localize later mapper versus perception versus controller failures.
5. Before expanding collection, update all fixed-registration gates together: existing `slam_experiment.plan` specifies exactly 16 flights/eight seeds, `manifest_records` enforces those exact counts/plans/source hashes, `load_episode` enforces map3x32, and the old model enforces map3x32 with fixed flattened dimensions. Reusing those loaders for larger datasets or map96 is a **blocking compatibility bug**, even if collection itself succeeds. Update source snapshots/hash provenance consistently; do not weaken validation or relabel old manifests.

Evidence: completed extension `campaign/evaluations/visible-{030..075}.json`; `campaign/arms/visible/epoch-{026,030,045,060,075}.json`; original SLAM `campaign/dataset/{train,validation}/manifest.json` and training NPZ action/map arrays; source `slam_{env,observation,model,training,experiment}.py`, `velocity_{control,model}.py`, `recovery_teacher.py`, and `scene_suite.py`. Large artifacts remain outside Git. No new media, checkpoints, datasets, or remote runtime artifacts were produced by this audit.
