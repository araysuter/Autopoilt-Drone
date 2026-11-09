# Local mapping input pilot

The preceding velocity overnight campaign ended after two five-epoch continuation
blocks and two corrective blocks failed to beat the original policy in navigation.
It stopped under its plateau/expansion gates, not because all ten hours elapsed.
No fresh confirmation was consumed. On physical-disturbance-v2:

| Checkpoint | Navigation goals /8 | Navigation collisions / exits | Recovery goals /24 | Recovery collisions / exits | Index |
| --- | ---: | --- | ---: | --- | ---: |
| Original epoch5 | 3 | 4 /1 | 9 | 13 /2 | 38.625 |
| Continuation5 | 2 | 6 /0 | 2 | 16 /6 | 20.750 |
| Continuation10 | 2 | 2 /4 | 12 | 8 /4 | 36.500 |
| Corrective5 | 2 | 2 /4 | 1 | 8 /15 | 24.125 |
| Corrective10 | 2 | 3 /3 | 6 | 8 /10 | 28.875 |

All above evaluations completed; zero timeouts/invalid trials. These are consumed
development results, not generalization proof. The original remains the incumbent.

## New independent contract

`slam224-map3x32-gru512-localstate13-bodyxyyaw20hz-v1` receives RGB224, local
state13 and a 3x32x32 map. LeViT supplies visual512; a spatial map CNN produces64;
telemetry produces64. GRU640-to512 carries memory and outputs normalized heading
vx, vy and yaw-rate commands at20Hz. Existing240Hz velocity/altitude stabilization
holds1m. All model weights train; visual BatchNorm statistics remain frozen.
The old policy/checkpoints are incompatible and preserved. Both new arms reuse
only the original pretrained visual backbone with the same fresh seed for all
other weights; this is not an old-policy continuation.

This is a **simulated sensor surrogate**, not ORB-SLAM or a trained visual SLAM
system. It integrates noisy heading-frame velocity and orientation increments,
plus simulated IMU/altimeter measurements. No continuously exact XY/goal vector
or global GPS coordinate reaches the policy. A local goal is specified once at
launch. Geographic destinations would require a separate global alignment.
The existing simulated stabilizer still uses ideal motion/altitude measurements;
this experiment does not prove the whole system works without GPS on hardware.

Depth comes from the same rendered forward90deg camera, limited to8m and a narrow
horizontal slice. Occupied, observed-free and visited cells are accumulated in a
64m launch-local grid, then cropped/rotated to an8m egocentric map. Unknown remains
unknown; no complete obstacle layout or occluded geometry enters the mapper.
Depth is an ideal simulated range measurement: RGB-only depth estimation, loop
closure, real VIO failure, radio delay and calibrated stereo are not modeled.
Odometry has fixed seeded biases and incremental noise; no truth resets occur.

## Registered paired experiment

-16 teacher flights per split: eight families, baseline and lateral drift at2s.
-Train seeds1700000–1700007, validation1710000–1710007; development1720000–1720007.
-These are inherited development layouts. Reserved1730000-series stays untouched.
-Every teacher flight must reach its destination safely; preserve failures and
 stop before learning if qualification fails. Hash source snapshots and arrays.
-Visible-map arm and zero-map arm use identical initialization/data/ordering,
 with map features retained in both architectures and zeroed inputs in the control.
-25epochs each in alternating five-epoch blocks; full ordered flights, TBPTT128,
 vision LR1e-5, other weights3e-4. Strict Studio MPS, no device fallback.
-Per-arm cumulative training cap10800seconds; block child cap1800seconds;
 evaluations1200seconds plus50seconds startup envelope. Whole campaign4hours,
 including an independent process-group watchdog for blocked filesystem operations.
-Finite gradients, actual all-component updates, file-based optimizer/RNG resume
 proof, no new swap and once-per-epoch SHA-verified NAS snapshots are mandatory.
-At each fifth epoch, evaluate eight normal plus eight lateral-drift development
 flights. Record success, collisions, exits, timeouts and invalid trials separately.
-Index70%navigation/30%lateral recovery; goal100, exit10, timeout5, collision0.
 This pilot's recovery coverage differs from the older24-trial suite. Compare
 the paired arms here; do not present the old index as directly interchangeable.
-A final zero-map ablation of the visible-trained epoch25 policy tests input
 dependence separately from the zero-trained control. No automatic larger run.

The private read-only dashboard shows collection, training and evaluation phases,
paired flight scores and current-arm train/validation command error. Data and
checkpoints stay local during compute and are hash mirrored to versioned NAS.
No HF canonical dataset replacement until the new data/experiment are reviewed.
