# Full-history wall drift and braking examples

This simulator-only corpus adds a controlled lateral drift toward an obstacle
after an expert prefix from takeoff. It records the actual pre-action camera,
causal 3x96x96 local map, state13 and corrective velocity/yaw target throughout
the disturbance and expert recovery. It is scripted disturbance imitation,
not learned-policy DAgger, real SLAM or real flight.

The twenty fresh training layouts use seeds 1920000..1920019; twenty separate
validation layouts use 1930000..1930019. Every existing environment family is
represented once in each split. Development/final layouts are never collected.
The model input/action contract and old datasets/checkpoints remain unchanged.

The v2 teacher applies the same state-based rule throughout: reduce speed when
closing toward nearby obstacles, damp unwanted lateral momentum, and reverse the velocity target if
the current momentum predicts inadequate clearance. While cancelling momentum,
its new tangent target is capped at 0.25 m/s. Privileged simulator geometry is
used only by the teacher and experiment diagnostics, never fed to the learner.

The registered pulse begins at 0.9..1.2 m obstacle clearance, commands 0.45 m/s
toward the nearest conservative obstacle surface for at most sixteen steps,
and ends early at 0.8 m clearance. Every qualified example must physically
reach the goal and hold it, without collision or exit, within 1200 steps.
The v3 data qualifier requires at least four disturbance frames whose correct
expert label differs from the executed bad command. Across each
twenty-flight split, at least five flights and twenty frames must show executed
far-from-goal braking against momentum, plus one hundred executed slow frames.
A safe steering correction does not need slowing or a reversed velocity target
in every environment. Scripted-only labels do
not satisfy these executed-repair counters. All labels remain useful observations.

Failed registered attempts are preserved and stop collection for review; no
seed replacement searches or hidden easier layouts are permitted. A first
prototype reached the goal but failed the executed-slow-frame requirement.
The first speed rule passed two flights but timed out on the third because it
penalized safe parallel-wall travel. V2 slows only closing motion and requires
predicted clearance to decrease before emergency braking. The same third seed
then reached and held the goal in867steps, instead of timing out at1200. The
fourth seed recovered by slowing/steering without a reversed target; it remains
registered, with zero braking frames honestly reported. All20 v2 training
routes completed. One validation route correctly steered away at full speed,
so v3 checks actual incorrect-command/correct-label disagreement in every flight
and preserves minimum executed braking/slowing coverage at corpus level.
There is no seed replacement or changed teacher in v3. Eleven focused CPU tests cover
teacher rotation/braking, phase-independent labels, qualification attribution,
payload integrity, pulse provenance, and train/validation namespace separation.
including unchanged nominal parallel-wall speed. The completed manifest, not
these pilots, is the authority for full-corpus status. Failed v1/prototype
artifacts remain archived and cannot enter the qualified v3 dataset.

Each split has source snapshots, manifest checksum, per-file hashes and complete
episode outcomes. Training ingress requires the matching source and all twenty
qualified families. Active files stay on the Studio; verified NAS archives keep
version history, with one selective canonical private HF release after completion.
The intended training mix retains all160 original flights and adds20 finish
repair plus20 wall repair flights, each once per epoch. Validation cohorts remain
separate. These changes require actual autonomous development flights to prove
an improvement; successful expert demonstrations alone do not establish one.
