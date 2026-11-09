# All-family recovery training, version2

The user authorized correcting the diagnosed failures, adding braking/reverse
examples in every environment family, and starting50epochs from the best flight
checkpoint of the previous map96 run. Preserve its full checkpoint and source
history. Finish the already-running epoch20 evaluation, then stop that learner
and select the best completed flight checkpoint, rather than the latest weights.

## Explicitly changed task and sensor assumptions

Use contract `recovery224-map3x96-gru512-localstate13-bodyxyyaw20hz-v2`.
Architecture/shapes remain LeViT256 + spatial96map + GRU512 + bodyvelocity/yaw3.
Initialize all model weights from a hash-verified completed map96v1 checkpoint;
optimizer, schedule, epoch and RNG start fresh because this is new data/task
training. This is not an exact resume of the old objective.

Success now requires physical distance<.22m AND horizontal speed<.08m/s for
20 consecutive20Hz steps. The teacher demonstrates damped arrival, reverse
motion and zero-command hold. Student inputs remain causal camera/map/estimated
telemetry; teacher routes, true poses, clearance and source action labels never
enter the model.

The default simulated VIO profile reduces velocity bias and yaw-rate bias50fold
to .0002m/s and .00006rad/s; velocity noise .003m/s and yaw increment noise
.0002rad/sqrt(s). This creates an explicit lower-drift baseline. It is not real
visual SLAM, loop closure or real-world GPS-denied proof. The original-noise
profile remains available as a separately labeled stress setting. New scores
must not be presented as directly comparable with old24-flight scores: both the
arrival condition and sensor assumption changed. Measure the original parent
under exactly the same new settings before learning.

## Registered data and qualification

All20 existing environment families are included. Training uses40 independent
layouts, validation20, and development20, with disjoint184/185/186 namespaces;
1870000–1879999 remains reserved. Each training/validation layout has baseline,
true near-goal overshoot, cross-track late correction and guarded DAgger cases.
Baseline flights retain the full route. Recovery launches are physically
initialized before the mapper starts and retain unknown/unseen map cells.

The pinned parent controls only a bounded DAgger prefix; the expert labels its
actual current states and takes over before losing conservative route clearance.
Both requested label and actual executed behavior action are recorded separately.
The teacher must physically finish and hold the goal. Preserve failed attempts;
never replace their seeds silently. Every family must contain measured reverse,
braking, stopping and goal-behind examples. Final manifests, per-file checksums,
sensor/source identity and successful rollout qualification gate learning.

Before long collection,40 real CPU teacher flights (overshoot and cross-track
in each of20 families) all reached and held the goal. This qualifies those
teacher scenarios, not learned-policy competence.

## Learner and measurements

Strict Studio MPS, all weights trainable, frozen BatchNorm running statistics.
Batch two ordered flights with128-frame chunks, persistent GRU state and detached
chunk gradients. Length-aware batch pairing reduces padding. Keep images/maps
uint8 in RAM with an explicit20GiB cache limit and stop on new swapouts.

Use scenario-balanced flight exposure with unweighted per-valid-frame command
MSE, replacing the old critical-frame loss multiplier. Track ordinary, recovery,
goal-capture and per-action errors separately. AdamW peak learning rates1e-5
for vision and1e-4 elsewhere; two warmup epochs, cosine decay to one tenth,
gradient clipping1 and weight decay1e-4. Bound to50epochs/eighthours with an
independent watchdog and retain one verified NAS checkpoint per epoch.

Before learning, run actual file-based next-update resume proof, initial
validation and parent evaluation. Evaluate full60 DEVELOPMENT flights every
fiveepochs: baseline/overshoot/cross-track on all20families. Use established
outcome points success100/exit10/timeout5/collision0, weighted70/15/15 across
the three equally family-balanced groups; also show actual outcome counts.
Partial/invalid evaluations are never eligible for checkpoint selection. Keep
latest, best validation and best flight identities separate. Preserve the parent
reference even when a child is worse. Complete the full new suite before claiming
improvement, and retain the original-noise stress check as a distinct follow-up.

The private read-only dashboard shows preparation, current-run errors and matched
parent/child flight evidence. Actual processes and the private runtime handoff
are authoritative; do not duplicate a healthy job or change its pinned checkout.

## Collection qualification correction

The first preparation attempt is retained as failed development of the collection
recipe. Its route-segment midpoint sampler could start a DAgger case inside the
goal guard, miss a safe corridor start, or select a route too long for the
recovery time budget. The corrected dataset schema v3 preserves the same layout
seeds and uses dense same-layout sampling with physical goal distance of3–5m,
clearance at least.8m and qualified remaining teacher route length of3–5m.
The collector independently checks launch qualification and records it. These
are privileged collection diagnostics, never model inputs. All60 train/validation
layouts passed geometry initialization checks; actual completion is still a
required gate on every collected flight. Preserve prior failed attempts and
source versions rather than replacing their records.
