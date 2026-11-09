# Larger remembered map and independent flight dataset

The user requested a96x96 map and substantially more diverse examples. The
completed32-map experiment did not reliably navigate: epoch60 reached1/16 goals;
epoch75 reached0/16, with12 collisions and4 exits. The best composite checkpoint
remains epoch25. See SLAM_FAILURE_AUDIT_2026-11-09.md for evidence and limitations.

## Scope and contracts

New model contract: `slam224-map3x96-gru512-localstate13-bodyxyyaw20hz-v1`.
96x96 cells at .25m cover24m around the drone. The persistent64m map,8m forward
depth sensor,90degree camera, RGB224, localstate13, GRU512, velocity/yaw action3,
20Hz guidance and240Hz altitude-holding controller remain unchanged. Unknown
space stays unknown; no hidden obstacle map, live GPS or future map is provided.
The map encoder retains a12x12 spatial grid before its64-feature projection.
Old code/contracts/checkpoints remain intact. This is simulated depth and noisy
odometry, not a real SLAM implementation or real-flight demonstration.

## Registered data

The old dataset has12,039 training frames,16flights and8layouts, not3,000 pairs.
New collection registers32 independent training layouts across8 families, four
layouts per family. Each has baseline, lateral-velocity and heading-error cases:
96train flights. Validation uses8separate layouts and24flights. Expected training
size is roughly60,000–80,000 frames; actual counts are recorded, never assumed.
The first acceptance floor is10,000 fresh training frames plus full registration
coverage and qualification of every flight. This is expert recovery data, not
learner-roll-in DAgger.

Seeds: train1740000–1740031; validation1750000–1750007; development1760000–1760007;
final1770000–1779999 is reserved and unconsumed. These are distinct from older
training/development/final namespaces. Never split neighboring frames randomly
across train and validation. Full flight order is retained for recurrent memory.

Each NPZ stores RGB224, binary occupied/free/visited map3x96x96, estimated state13,
expert normalized action3, pre/post timestamps, terminal flags and teacher-valid
flags. Inputs are copied before the action executes. Separate labels record the
expert's validity and timing; disturbance records preserve causal alignment.
Maps use lossless uint8 storage and become float at the model boundary. Source
snapshots, registered plans, file hashes, totals and action-frequency counts are
validated. Partial or unsafe episodes remain saved and cannot pass acceptance.

## Preparation and next training decision

`scripts/slam96-prepare.py` collects train and validation on CPU under one bounded
watchdog, validates both and mirrors all final data to verified mounted NAS.
`scripts/slam96-dashboard.py` shows preparation progress and labels the older
32-map graphs separately. Source is pinned in a new checkout. Bulk data stays
on Studio in its Time Machine-excluded task root; NAS retains the version.

No long training run is automatically launched. First verify actual full-model
MPS forward/backward with real examples and review action balance. The old data
are97.77% strong-forward commands, and some collisions begin despite obstacles
already visible. More context alone is not a demonstrated fix. The next pilot
should emphasize turn/recovery chunks while preserving sequence context, measure
actual flight success every few epochs, and retain the best flight checkpoint.
Further learner-state corrections require physically qualified expert takeover.
The global expert can choose routes using unseen geometry; this remains a known
label-observability limitation requiring separate causal-planner investigation.
