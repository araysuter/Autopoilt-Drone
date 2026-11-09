# LeViT sweep results and next experiment — November 8, 2026

## Decision

Do not promote a checkpoint or launch another long run of the same supervised recipe. Start a small, controller-backed navigation experiment while retaining the current LeViT/GRU model as a comparator. The evidence supports changing the learning problem and correcting state coverage before increasing model capacity.

This is a simulator-only conclusion. All checkpoints remain unchanged. The new tests below are diagnostics, not untouched final evaluations or deployment qualifications.

## Verified sweep outcome

The Studio completed three arms of 25 epochs each, approximately 10 hours 51 minutes after launch. There is no active training process. Every epoch receipt reports zero new swapouts; the latest local checkpoint of each completed arm matches its NAS copy and recorded SHA256.

| Candidate | Safe successes | Collisions | Boundary exits | Navigation score |
|---|---:|---:|---:|---:|
| Common parent, original epoch 76 | 0/20 | 17 | 3 | 1.5 |
| Control, additional epoch 25 | 0/20 | 14 | 6 | 3.0 |
| Vision learning rate 3×, additional epoch 25 | 0/20 | 12 | 8 | 4.0 |
| Throttle loss 4×, additional epoch 25 | 0/20 | 11 | 9 | 4.5 |
| Highest numeric score: throttle arm, epoch 15 | 0/20 | 7 | 13 | 6.5 |

All nine evaluated candidate checkpoints (epochs 5, 15, 25 of three arms) completed their 20-flight evaluation with zero safe goals. All thirteen exits for the highest-score candidate were altitude violations. The scalar score cannot justify promotion: it rewards exits slightly more than collisions, but neither is acceptable navigation. Retain the registered score definition for historical comparisons; show success and failure counts first.

The recovery-data arm did not train. Its collector traversed optimizer state dictionaries and called `lower()` on an integer key. The recovery expert completed 49 successful trials, then raised `unsafe_origin` in the fiftieth case (family funnel_gates, lateral-velocity disturbance). This is a teacher clearance rejection, not proof that the physical scene is unrecoverable. Its 60-trial qualification is incomplete and the composite score remains unavailable. Do not portray this run as evidence against corrective-data training.

The noon extension did not activate because the coordinator finished its eligible arms before its initial deadline. Its receipt says `no-continuation-needed / complete-with-blocked-arm`.

## New experiments run on the Studio

Fixed diagnostic checkpoint: throttle-loss epoch 15, SHA256 `d5f4cf5e985c59be8314502ce15ec26cf6b18f493035c2c373645387ac18bc94`. This was chosen for the diagnostic because it had the highest registered numeric score, not because it was a successful policy.

| Diagnostic | Safe goals | Collisions | Exits | Interpretation |
|---|---:|---:|---:|---|
| Unmodified candidate on development layouts | 0/20 | 7 | 13 altitude | Recorded sweep comparator |
| Same candidate; replace only collective with state-feedback altitude control | 2/20 | 16 | 2 horizontal | Removes altitude exits, but obstacle navigation remains poor |
| Unmodified candidate on 20 sampled training layouts | 0/20 | 5 | 15 altitude | Failure is not limited to unfamiliar layouts |
| Privileged expert on identical 20 development layouts | 20/20 | 0 | 0 | The courses and control interface are workable for the expert |

The altitude intervention uses observed altitude, vertical velocity, roll and pitch to regulate a one-metre target with tilt compensation. It does not use obstacle geometry. The executed collective is fed back as the previous actual action. This changes the policy and observation history; it is a diagnostic hybrid, not a score for the original neural policy. More collisions can occur because the vehicle now continues in bounds long enough to encounter obstacles. Two successes are encouraging but not a qualified replacement.

The privileged expert uses geometry unavailable to the RGB student. Its result verifies a usable baseline, not that the student's sensory information is always sufficient to infer the same route.

### Input-dependence probe

On the first 128 frames of each of 30 validation episodes (3,840 frames total, not the whole validation dataset), the same checkpoint produced:

| Input condition | Normalized command MSE | Relative to normal |
|---|---:|---:|
| Normal inputs with recorded previous expert command | 0.001324 | 1.00× |
| Blank RGB, otherwise unchanged | 0.001712 | 1.29× |
| Feed model's previous prediction instead of expert previous command | 0.004000 | 3.02× |
| Replace previous command by hover | 0.011306 | 8.54× |
| Reset GRU every frame | 0.007997 | 6.04× |

During this offline probe the images and telemetry remain recorded expert observations. Feeding the model's previous prediction therefore isolates command-history feedback; it does not simulate the resulting changed physical trajectory. Blank images and hidden resets are also distribution shifts.

The model responds to images and memory. Memory is not simply absent or reset incorrectly. The strong command-history sensitivity and threefold error increase when feeding its own commands support an exposure-mismatch diagnosis. These tests do not prove it copies previous commands exclusively or quantify the need for a larger encoder.

## Dataset findings

The current LeViT contract has 120 independent training layouts, six per family, yielding 88,374 training frames; validation has 30 distinct layouts and 22,282 frames. Older waypoint datasets are different contracts and cannot be counted as current control-label coverage.

Fewer than one percent of training frames are outside altitude 0.95–1.05 m. The base collective range is about 0.426–0.471, while the registered low-altitude recovery would request about 0.544 before tilt compensation. The action range allows that value; the demonstrations scarcely teach it.

Copying the previous command achieves full-validation MSE 0.000792. Thus low offline error has a weak baseline. A simple linear telemetry model also predicts base collective well. These observations support delegating routine stability to a controller and measuring actual flight success.

See [the source and dataset audit](LEVIT_CONTROL_AUDIT_2026-11-08.md) for exact distributions and checks. No obvious unit, action alignment or recurrent-reset bug was found; this is not exhaustive proof that all simulator semantics are correct.

## What research changes about the plan

The [literature review](AI_DRONE_LITERATURE_REVIEW_2026-11-08.md) covers ten representative methods and classical baselines. Strong racing systems often use structured geometry or state estimation; they are not generic RGB models trained only on successful command demonstrations.

[Learning High-Speed Flight in the Wild](https://rpg.ifi.uzh.ch/docs/Loquercio21_Science.pdf) is a useful unknown-obstacle reference: it learns short candidate trajectories from depth and state, and uses a tracking controller. This motivates testing the representation, trajectory choice and tracker separately. Its sensors and training distribution differ from ours; its published success does not qualify our implementation.

Prior local MobileNet/waypoint experiments already exposed appearance sensitivity, near-goal retreat and teacher/tracker mismatch, and some already used DAgger. Returning to the old code or merely adding memory is not a new solution. The new experiment must explicitly address those issues.

## Next experiment, with stop/go criteria

1. **Repair measurement and teaching first.** Fix checkpoint seed traversal and test it against integer optimizer keys. Preserve the recovery suite's existing partial result. Diagnose the invalid expert origin; record invalid cases rather than dropping them. Qualify recovery teaching on new training-only disturbances before producing labels. Any changed evaluation protocol needs a new version.

2. **Introduce a new controller-backed action contract.** Keep RGB + telemetry + recurrent memory initially. Predict bounded body-frame desired velocity or a short local trajectory; let an independently validated velocity/altitude controller produce roll, pitch, yaw rate and collective. Start with the simplest velocity interface and explicitly test stopping, turning, braking and goal capture. Do not reinterpret existing action weights; use a fresh head and labeled data. GRU512 remains the initial capacity, not a new tuning dimension.

3. **Prove learnability on a deliberately small set.** Use eight fixed training layouts plus separate development layouts. Require the teacher/controller to solve them first. Then train a short 5–10 epoch pilot and measure actual flight on training layouts as well as development. A proposed diagnostic gate is at least 7/8 safe training-layout completions over repeated starts before funding another large sweep. Failure even on these layouts calls for supervision/input/interface debugging rather than a larger random dataset. This is an overfit diagnostic, not a generalization claim.

4. **Collect real corrective histories.** Mix normal demonstrations with contiguous learner-visited states and verified expert recoveries: drift, braking, overshoot, altitude/speed errors and wrong approaches. Retain actual previous actions and causal ordering. Train the teacher's correction at each visited state; do not treat a crashed action as the desired label. Preserve unrecoverable states separately. Compare against an equal-update expert-only control.

5. **Separate geometry from appearance and capacity.** If the corrected interface still collides, run a separately labeled simulator-depth or oracle-geometry baseline through the same tracker. Success there would motivate better geometric perception (for example, training-only depth/free-space supervision), not automatically a larger backbone. Ground-truth depth is a diagnostic sensor condition, not a claim that a single real camera supplies it. Use new layouts and independently randomized colors; count obstacle encounters and decisions rather than adding near-identical frames.

6. **Expand only after the pilot succeeds.** Broaden independent obstacle arrangements, route alternatives, starts, speeds and appearances. Compare on paired development seeds, then freeze a candidate before fresh confirmation. Consider multi-hypothesis trajectories if left/right route ambiguity or stalls remain. Consider RL for closed-loop progress/recovery only after the simulator, teacher and controller are reliable. A 300M model or world model is a later hypothesis, not the next default run.

A controller-backed student may still fail because an omniscient teacher chooses routes the student's forward camera cannot infer. Test local observability and alternative safe route labels rather than forcing an unobservable global shortest-path decision.

## Evidence and storage

All new probes used the existing pinned Studio checkout `92b81a135379c7cce279c285ba6c500e1c3557cd`, unchanged checkpoints and bounded execution. Flight probe and input probe scripts, traces and JSON outputs are archived under:

`/Users/generator/ai/drone-levit-sweep-001/runs/sweep-001/diagnostics-20261108`

and verified byte-for-byte on mounted NAS:

`/Volumes/ML_Checkpoints/drone-model/runs/levit-sweep-001/diagnostics-20261108`

A compact results extract is [saved alongside this report](LEVIT_SWEEP_DIAGNOSTICS_2026-11-08.json). These repeatedly inspected scenes remain development evidence. No new training run was started during this investigation.

