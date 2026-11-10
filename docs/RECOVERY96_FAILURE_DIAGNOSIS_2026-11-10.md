# Recovery96 continuation: route failures and targeted data plan

Snapshot: completed branch evaluations at epochs 5, 10, 15, 20, 25, 30 and 35.
The authorized learner remains running toward epoch 50; no running source,
dataset, optimizer, schedule or model contract was changed for this analysis.
All work below used recorded traces and CPU array inspection, without new
policy inference or simulation. This is simulator-only development evidence.

## What the score is doing

| Branch epoch | Composite index | Full-route goals / 20 | Short recovery goals / 40 | Collisions | Boundary exits | Timeouts |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 5, selected best | 60.25 | 9 | 38 | 10 | 0 | 3 |
| 10 | 58.175 | 8 | 40 | 11 | 0 | 1 |
| 15 | 35.25 | 1 | 40 | 9 | 0 | 10 |
| 20 | 48.90 | 5 | 40 | 7 | 0 | 8 |
| 25 | 48.20 | 5 | 40 | 11 | 0 | 4 |
| 30 | 52.05 | 6 | 40 | 8 | 0 | 6 |
| 35 | 58.35 | 8 | 40 | 10 | 0 | 2 |

The index is 70% full-route outcome, 15% overshoot recovery and 15% cross-track
recovery. A success earns 100, exit 10, timeout 5 and collision 0 before these
weights. It is not accuracy or a percentage of all flights completed. All
seven complete evaluations share the same 20 development layouts. Repeated
inspection does not provide 420 independent layouts or untouched test evidence.

The deep epoch-15 dip is primarily an increase in stopping short: ten route
timeouts versus one at epoch 5, while collisions changed from ten to nine.
The latest verified evaluation recovered to 58.35, but has not surpassed 60.25.
The best flight checkpoint remains distinct from latest and validation-best.

## 1. Stopping short after a full route

All 32 baseline timeouts across these seven evaluations ended 0.231–0.899 m
from the destination. Each moved at most 0.210 m over its final ten seconds.
The task requires distance below 0.22 m and horizontal speed below 0.08 m/s
for one second. These are premature stopping failures, not simply too little
time to traverse the course.

At epoch 35:

| Development layout | Actual distance | Model-observed horizontal distance | Final-two-second mean speed | Result |
| --- | ---: | ---: | ---: | --- |
| Staggered poles | 0.423 m | 0.425 m | 0.0062 m/s | Timeout; never entered goal radius |
| Crate yard | 0.315 m | 0.306 m | 0.0063 m/s | Timeout; never entered goal radius |

The observed position is close to the actual position in these two cases, so
large odometry drift does not explain them. The model's commands are nearly
zero despite an observation that still reports distance remaining.

The data gap is specific. Base training has 9,332 frames in the observed
0.22–1.2 m goal-capture band, but zero are student-driven. There are zero
full-route baseline frames with speed below 0.05 m/s while still in that band.
The separate hardcase corpus also has zero such stationary full-route frames.
Only 46 exist in base data, all in short-reset overshoot demonstrations.

Full-route demonstrations enter this band at median step 683 (34.15 seconds);
short-reset overshoot and cross-track scenarios start there at step zero.
Thus good short recovery scores do not establish that the same behavior works
after a long route. Recurrent-history effects are a hypothesis, not a proven
GRU defect: image, map and trajectory distributions also differ.

The teacher does not contain a premature zero-label rule. None of the 9,332
base finish-band targets has horizontal normalized norm below 0.05. Its zero
hold requires distance below 0.10 m and speed below 0.06 m/s. Timestamp and label
alignment checks passed. The gap is coverage of model-induced stopped states,
not an established label-timing bug.

## 2. Turns and obstacle clearance still cap performance

Epoch 35's ten collisions all occur before goal capture. During the final two
seconds of each failed flight, average forward targets remain 0.475–0.521 m/s,
close to the 0.55 m/s forward command limit. Some turn strongly; others make
little sideways correction. They generally continue advancing while clearance
runs out. Post-contact speed can be low because the collision itself slows
the drone; use the preceding commands and speeds when interpreting this.

| Repeated development layout | Latest failure location | Evidence across evaluations |
| --- | --- | --- |
| Central islands | First large block, 4.20 s into flight | Collision at all seven checkpoints; six at first block |
| Double chicane | First turn, 5.76 s into flight | Collision at all seven; latest regresses from epoch-5's later obstacle |
| Side switch | Second wall, 21.79 s | Collision at all seven; five at the second wall |
| Alternating gates | Last wall, 33.37 s | No success at any of the seven checkpoints |
| Diagonal posts | First obstacle band, 6.56 s | No success at any of the seven checkpoints |
| Wide slalom | Middle gate, 23.34 s | Unstable: success at epoch 30, collisions at most others |

Crate yard is the sixth layout without any success; it alternates between
collision and stopping short. Layout-specific observations should not be
generalized to every possible example of a family.

There is occupied-map evidence in the wide forward region during the final
two seconds of every epoch-35 collision. That is not proof that the exact
colliding surface was correctly represented or that the policy attended to it.
The diagnostic stores counts, not the input map pixels, so a map-visibility
or map-use root cause remains untested.

Base data has normal deceleration, but scarcely any deliberately slow
obstacle maneuvering: beyond 1.5 m from the goal, only five target velocities
have horizontal magnitude below 0.2 m/s. There are six opposite-momentum
braking frames, versus 1,131 frames that reduce commanded velocity along the
current motion. Do not describe this as an absence of all slowing examples.
The teacher's ordinary route-following rule largely aims at a lookahead point
at cruising speed; only its near-goal branch explicitly damps velocity.

## Why not simply add more of the last hardcase dataset?

The previous hardcase pilot already used full-route student trajectories and
expert correction labels. It scored zero full-route successes, so copying that
recipe is not supported by the evidence. Its 20 training flights contain 4,959
student-driven frames and 116 far-from-goal opposite-momentum braking frames.
Nineteen takeovers were triggered by clearance, one by the step cap, and none
by a stalled finish. Only 11 finish-band frames were student-driven; none was
a stationary-outside-goal example.

That pilot also replaced 20 nominal flights rather than preserving them and
adding targeted data. Frame/update exposure changed between recipes. We cannot
attribute its regression solely to either data quality, mixing, teacher timing
or learner behavior from this comparison. No chronology or label-corruption
fault was found in the compact array audit.

## Recommended next experiment

Keep the active 50-epoch run intact and retain its flight-selected best.
Do not substitute its last weights just because they are newer. After the
current run, start a separate, versioned experiment from the highest verified
flight checkpoint, with two small changes tested separately:

1. **Full-route finish repair.** On fresh training layouts, let the selected
   policy arrive with its actual camera/map/GRU history. Detect low progress
   while 0.22–1.2 m from the goal, label the actual pre-action observation with
   the expert's correction, and qualify recovery through stopped-goal success.
   Include deliberate safe stops and small lateral offsets in this band after
   full approaches. Preserve complete histories, timestamps and termination
   labels. Short isolated clips with memory reset do not test the same gap.
2. **Earlier obstacle recovery.** On different training layouts, collect
   approaches with heading/lateral/momentum errors before narrow gates and
   corners. Qualify a teacher that slows, yields lateral clearance, turns, and
   resumes, rather than merely labeling late states at cruising speed. Trigger
   interventions while physically recoverable; preserve rejected attempts.

Register new training/validation seed namespaces only after checking all
existing manifests. Never copy these inspected development layouts into data.
Start with a small teacher-qualified sample and balanced, additive mixing that
retains the original nominal flights. Report actual frame/update exposure;
avoid letting long hardcase prefixes dominate a nominally equal flight count.

Use a matched continuation control and short five-epoch pilots from the same
parent before scaling data or committing to another long run. Compare complete
registered navigation/recovery outcomes and failure mechanisms, not just MSE.
If enough gain is demonstrated, freeze the candidate/settings before separate
fresh-scene confirmation. Consumed scenes remain development evidence.

A separate bounded evaluation can test the memory hypothesis after the GPU is
free: replay the same logged failing observations with intact versus reset or
shorter history, holding frame/map/state fixed. Such a probe diagnoses action
sensitivity; it is not itself a valid autonomous flight score. Do not train the
current run on its evaluation trajectories.

## Evidence and reproducibility

- Exact learner source: `bfb74a048d56a5ef711e49bc967f17ffdc201ce3`.
- Model contract: `recovery224-map3x96-gru512-localstate13-bodyxyyaw20hz-v2`.
- Best epoch-5 SHA256: `b4c3840e7500985bb25192a425f9359c1c0d62ed967b674817cb81c15a3ff0ac`.
- Compared epoch-35 SHA256: `bd99a7d73c14aa790a0a25505005bf38eb4ad162d95d98788cbc5dd21b22c015`.
- Seven raw full60 summaries recomputed and checked against their registrations,
  source checkpoint identities and NAS raw-file hashes. Epoch-5 and epoch-35
  checkpoint bytes were independently rehashed on Studio and NAS. Every included
  epoch receipt reports finite recorded metrics, verified NAS and no new swap.
- Training command MSE fell from 0.004464 to 0.000907 (about 80%); validation
  MSE moved from 0.020800 to 0.020040 (about 4%). This is consistent with fitting
  existing demonstrations much faster than improving behavior on unfamiliar
  states. It does not prove a particular capacity or recurrent-memory cause.
- Reproduction artifacts, plots, manifest hashes and compact per-flight results
  are in `.runtime/recovery96-sweep-001/diagnostics-nov10/` locally and the
  campaign's `diagnostics-nov10` folder on Studio/NAS.
- Source references: `recovery96_evaluation.py` (flight registration/traces),
  `recovery96_env.py:168` (goal capture), `velocity_control.py:163` (route teacher),
  `recovery96_sweep_training.py:40` (hardcase replacement),
  `recovery96_training.py:106` (chronological recurrent chunks).

No architecture change, new training-data collection, source deployment or
new learner was performed during this audit. Collection and short pilots above
are the next proposed experiment, not completed evidence.

Subsequent authorized preparation: the user asked to build the new examples
while a subagent handles private model publication. Read
`RECOVERY96_STOP_REPAIR_2026-11-10.md` for the separate CPU-only controlled
disturbance corpus. This does not retroactively turn the diagnostic traces or
the published development teacher references into training data.
