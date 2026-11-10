# Full-history stop repair preparation

The continuation audit found that all 32 route timeouts at branch evaluations
5–35 stopped 0.23–0.90 m outside the destination. Existing baseline and full-route
hardcase training data contain no frames that are both slower than 0.05 m/s and
0.22–1.2 m from the goal. Short-reset recovery success does not fill this gap.

The user authorized building new examples alongside healthy training. The
current learner remains pinned to its old source/data and continues unchanged.

## Registered corpus

- New dataset schema: `recovery96-fullhistory-scripted-stop-repair-v1`.
- Unchanged model contract: `recovery224-map3x96-gru512-localstate13-bodyxyyaw20hz-v2`.
- Twenty fresh training layouts: seeds 1900000–1900019, one per environment family.
- Twenty separate validation layouts: seeds 1910000–1910019, one per family.
- The existing development/final seed ranges and development teacher references
  are excluded. Collection refuses development or final split names.
- Inputs remain RGB224, three-channel 96-cell causal map and state13. Simulator
  geometry and actual pose are used only by the expert, intervention guards and
  diagnostic labels; they are not additional policy inputs.

Each flight starts at the ordinary route origin and retains every observation.
The expert flies the route until 0.45, 0.60, 0.80 or 1.00 m from the destination.
A scripted zero-velocity/yaw command creates a short premature stop; the expert
continues labeling the actual state with the corrective command throughout.
After at least three seconds and a qualified stationary-outside-goal interval,
expert execution resumes until successful capture and hold.

This is **controlled disturbance imitation data**, not current-policy DAgger.
`behavior_scripted` marks the intervention; `behavior_student` is always false.
The target and executed command remain separate. There is no teleport, memory
reset, ideal pre-filled map, or replacement of a failed layout with an easier one.

## Acceptance and bounds

The collector uses one CPU physics/rendering worker and no policy inference.
Each flight is capped at 1600 steps (80 simulated seconds). A pause lasts
60–100 steps, and qualification requires at least 20 low-speed corrective
examples outside the goal, at least 20 subsequent expert repair steps, and a
physical successful hold: distance <0.22 m, speed <0.08 m/s, twenty consecutive
steps. Collision, exit, wall-budget, invalid label, missing trigger, or failure
to finish makes the attempt ineligible and stops expansion for review.

Raw arrays, pre-action labels, actual executed actions, transition times,
phase events, outcomes and source snapshots are retained with hashes. Unexpected
exceptions create a failed attempt with an explicit incomplete-buffer notice;
the collector never claims an unavailable trajectory was saved. Resume rejects
failed final attempts, changed source identity, duplicate or out-of-plan cases.

Initial two-flight real-physics qualification passed: 806 and 836 frames,
103 stationary-outside-goal correction frames combined, both finishing without
collision or exit. Eight focused CPU tests check causality, honest behavior
attribution, bounded pauses, qualification and rejection of malformed evidence.
These prove collection mechanics, not any learned-policy improvement.

## Use in a subsequent learner

Preserve the original nominal corpus and compare a bounded additive mix with
a matched continuation control from the selected best flight checkpoint. This
schema requires an explicit new training ingress/identity; do not bypass the
running trainer's old manifest checks or replace its data in place. Check total
RAM-cache budget and actual optimizer/frame exposure before a short pilot.

The next separate collection target is earlier slowdown/turn repair around
obstacles. Qualify those teacher maneuvers independently, rather than combining
two untested changes or repeating the regressed hardcase-replacement recipe.

Storage: active data in the Studio's excluded task directory, immutable NAS
version after mount/hash verification. Private HF data publication follows
dataset qualification and the existing selective storage policy. Dataset
preparation does not itself authorize an unreviewed follow-on training run.
