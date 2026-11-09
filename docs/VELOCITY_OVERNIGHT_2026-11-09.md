# Velocity pilot review and overnight registration

The user authorized a ten-hour maximum on the Studio on November 9, 2026.
This is simulator-only navigation. Old checkpoints and data remain immutable.

## Measured pilot

Five epochs completed in 591.3 seconds on strict PyTorch MPS. All five checkpoints
match their NAS copies and recorded SHA256; every receipt reports zero new swapouts.
The preflight verified finite updates to vision, projections, telemetry, memory
and control plus file-based optimizer/RNG continuation.

| Measure | Epoch one | Epoch five |
| --- | ---: | ---: |
| Training command MSE | 0.042667 | 0.018067 |
| Validation command MSE | 0.024666 | 0.018217 |

Epoch-five SHA256: `f2853090f7efc52b7608d58a09cae03971e160b740341ba318755e9d376444b3`.

| Suite | Goals | Collisions | Exits | Timeouts | Invalid setup |
| --- | ---: | ---: | ---: | ---: | ---: |
| Training layouts | 4/8 | 1 | 3 | 0 | 0 |
| Development layouts | 3/8 | 4 | 1 | 0 | 0 |
| Legacy recovery development | 7/24 | 9 | 2 | 0 | 6 |

Legacy recovery applied only 18 of 24 disturbances. The six rejected origins were
collision-free but failed a teacher route check. Exact command replay reproduced
all six poses without position error; the new physical-only disturbance gate
applied all six without contacts or XY relocation. This verifies the test setup,
not recovery success. Preserve the legacy result and rerun the original checkpoint
on the new registered evaluation suite before ranking candidates.

The model still under-turns. Only 11.18% of training frames and 10.42% of validation
frames have absolute normalized expert yaw above 0.3. On six failure-selected
traces, exact replay with shadow expert labels showed weak or opposing turns;
these are diagnostic examples, not population estimates. Altitude stayed legal
in all baseline evaluations. Epoch-five loss is still falling, so this is evidence
for continued learning and corrective exposure, not another backbone replacement.

## Fixed overnight schedule

1. Re-evaluate the original epoch-five policy on physical-disturbance-v2: eight
   training, eight development navigation and 24 recovery trials.
2. Recollect the same 32 training and 32 validation demonstrations under the new
   pinned sources. Validate source identity, observations/actions, whole-flight
   ordering, successful outcomes and disturbance provenance.
3. Continue the original policy in five-epoch blocks, at most 30 new epochs.
   Vision LR remains 1e-5, other LR 3e-4, 128-frame chunks; all vision weights train.
4. If development is not yet strong, collect 32 training-only learner roll-ins at
   2–4, 8–10, 16–18 and 24–26 seconds. Keep every failed flight and rejection reason.
   Training requires at least 16 successful whole flights covering all eight
   families. Add these at no more than 25% of training frames and run up to 30 epochs.
5. Expand only after at least 6/8 training goals and no navigation regression
   against the original policy. Collect 128 demonstrations on 32 new TRAIN layouts,
   seeds 1740000–1740031. All demonstrations must qualify. Add these to the original
   training split, leave validation unchanged, and run up to 30 epochs.

A stage continues from its latest exact resumable checkpoint. The best flight-tested
checkpoint, which may be earlier, initializes the next stage with a fresh optimizer.
Stop a stage after two blocks without better flight performance. Do not run an
unbounded repetition. Time, source/data failure, nonfinite values, new swap or
checkpoint/NAS mismatch stops work. One learner/evaluator owns MPS at a time.
Each completed epoch is versioned on the verified NAS. Uploads are not a prerequisite
for compute. Source, initial policy, data, stage parameters and results are recorded.

## Evaluation and selection

Repeated development layouts are not untouched tests. Compare safe navigation
successes first, recovery successes second, then fewer collisions/exits; use training
success only as the final tiebreak for learnability. The dashboard also shows the
registered index: 70% navigation and 30% recovery, using 100 points for a safe goal,
10 for an exit, 5 for timeout and 0 for collision. An invalid trial withholds the
index. A higher index caused only by leaving the course is not model promotion.

Strong means at least 7/8 development navigation goals, 20/24 recovery goals and
6/8 training goals with valid complete coverage. Freeze candidate hash/settings
before explicit fresh confirmation, when sufficient budget remains. Confirmation
uses 32 reserved seeds 1730000–1730031 across the same eight families, with 32
navigation and 32 deterministic disturbance trials per model. Compare candidate
and original parent on identical cases. No training follows confirmation in this
campaign. If these results later guide iteration, they become development evidence
and a new fresh confirmation set must be reserved. No real-flight claim is supported.
