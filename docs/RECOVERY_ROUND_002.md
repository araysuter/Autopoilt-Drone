# DAgger recovery and longer action memory

This is a simulator-only experiment. The original planner remains the baseline;
new data, lower supervised loss, and a longer memory are not proof of improved
closed-loop navigation. Original datasets and checkpoints remain unchanged.

## Diagnosis

Instrumented replay reproduced all 45 selected saved outcomes. The five new
timeouts were moving loops in crate yard, side switch, offset corridor and cross
streets. Both earlier control policies completed those five layouts. The replay
also found unsafe predicted segments before five collisions and an out-of-bounds
target before a boundary exit. These are observed failure mechanisms, not proof
of a single underlying cause.

Across the timeout traces, 89 nontrivial position returns had lags of 2.3–23.4
seconds. A 12.7-second history covers 74 of those events; 15 exceed it. Extending
the old 1.5-second window is a justified experiment, but does not give the model
a persistent map or guarantee that it will never retrace a route.

The old teacher could direct an off-route drone back toward a historical route
when a shorter safe route existed from its current position. The replacement
teacher computes a canonical current-position-to-goal visibility-graph route.
Scene geometry and teacher diagnostics remain privileged supervision and never
enter the learned policy's inputs.

## Teacher acceptance

The accepted quality report contains 51 successful recovery cases and two
correct unsafe-origin rejections. Actual student prefixes replayed with zero
position and velocity error. The initial rejected report is preserved: two
probes began inside the supervision clearance, so they were retained as negative
controls and replaced by earlier safe prefixes for the positive recovery gate.

Accepted report SHA256:
`f812c7ba0d43c48966de77f1214eba7d0d342ab329056ce7cc2c52c2a010398d`.
Teacher source SHA256:
`19cc7ab2056e8d3fa833e0424e697617a4107a20d171d350afd14efbe6e7f5ae`.

This demonstrates bounded recovery from tested safe states, not universal
recoverability. Invalid origins are excluded as target labels, not erased from
the raw observations.

## Collection and learning contract

Collection completed 180 initial flights and 60 recovery forks, with 86,260
recorded image observations in nine immutable source manifests. All 60 teacher
recovery flights succeeded. Observations include replayed prefixes; this count
does not mean 86,260 distinct scenes or independent examples. The allocated raw
files occupy about 21.8 GB, including validated unused zero-filled array tails.
There are 77,609 eligible target endpoints. All 5,035 invalid expert-label rows
remain in the raw data and are masked from supervision; recovery context-only
prefix rows are also excluded as targets.
It covers 20 scene families, emphasizing the observed failure families and
including geometry perturbations. Training and validation have separate scene
groups; related student and recovery flights stay in the same split. Historical
evaluation scenes and new reserved tests are excluded from collection.

Student rollouts retain the policy's actual actions and failures. Recovery
flights replay a saved student prefix exactly, then let the teacher take over
from a safe earlier state. The prefix supplies causal memory context but no
recovery target endpoints. Failed teacher recoveries remain in the raw dataset
with all recovery endpoints masked out. Each observation retains its image,
telemetry, label validity, and the exact eight completed 80 Hz command samples.

The collection's first attempt stopped on a progress-checking race when a
temporary flight directory was atomically renamed. A runtime-only disk-scan
fix resumed from the committed flights under the original deadline. No model,
teacher, collection source, plan, or completed flight was replaced. Original
logs and the corrected runtime wrapper are preserved in the provenance archive.
The round completed with full array-hash and grouped-split verification.
Its manifest SHA256 is
`12cc34411018bf0b3b8f632aa1acff662e86796229c90b91bd24e3866d64cc6d`.

The new model contract is
`mobilenetv3large224-state13-action9-context128-gru256-waypoints3-v1`.
It combines frozen MobileNet image features, the existing 13 telemetry inputs,
and nine values describing the previous completed command interval. It uses
128 observations at 10 Hz, spanning 12.7 seconds, with the same causal window
and episode reset in training and evaluation. A 256-unit recurrent memory head
learns a correction to the original planner. Its final correction layer starts
at zero, reproducing the parent before training. Total parameters: 6,335,810;
trainable parameters: 1,385,993. No physical-prediction head is added.

Training mixes equal numbers of original anchor and new DAgger endpoints.
Original anchors match the frozen parent's predictions; they do not reuse the
old teacher's conflicting targets. New DAgger examples learn valid new-teacher
targets, with episode balancing and extra sampling around failures. Original
encoder features are reused without retraining or changing the parent.

## Verification and training gates

The six-flight production pilot retained both student collisions and completed
both safe teacher recovery forks. Backup validation covered all 15 array types,
hashes, finite values, command timing, recovery prefix evidence and split groups:
2,438 observations, 2,225 target endpoints and 19,488 commands.

Actual Studio MPS tests passed forward/backward, frozen-parent preservation,
action-history sensitivity and window/session parity. Among tested batch sizes
64, 128, 256 and 512, batch 512 had the highest synchronized training throughput
in the isolated model benchmark. This does not guarantee full-run throughput.
Actual feature-cache parity was within 1e-5, both 64/128 contexts passed causal
sampling checks, and completed-cache resume performed no re-encoding.

The integrated teacher/model/collector/cache/trainer/evaluator/backup/dashboard
test selection passed 128 tests. Actual Studio MPS training also passed an exact
resume test: three updates, a SHA-verified restore from the mounted NAS, and two
more updates produced bitwise-identical model, optimizer, RNG and accumulated
training state to five uninterrupted updates. The frozen parent stayed unchanged,
the memory parameters changed, and there was no new swap. This was a five-update
preflight, not a completed epoch or navigation-improvement result.

The full feature pipeline also passed causal-history, endpoint-mask, grouped
split and resident-loading checks. Training uses 246,325 eligible targets and
validation uses 50,068, including the original anchor views. All features fit
in 4,745,132,712 bytes of resident arrays (about 4.42 GiB). No pilot flights are
included. The NAS feature snapshot verified all 5,932 files and retains an
explicit source-path mapping for restoration.

The lossless raw dataset version is
`b72dcde0ad69f8c812783ce5388de2bfe81c701c1afb8366e91d3c3e0981da68`,
published under `datasets/planner-dagger-v1` on the NAS. Its payload and
completion index total 2,537,604,308 bytes. All file hashes passed after copying.
The backup's old 8 MiB/s NAS cap was raised to 64 MiB/s by a recorded runtime
wrapper; source and prepared archives were unchanged, and verified partial
files were reused. The same version is now complete in the existing private HF
bucket. All 398 payloads and the completion marker were restored and SHA-checked
on the Studio, including every member of all 240 archives. Privacy was verified
before and after publication, and older versions remain untouched. Combined
working and backup storage is approximately 37.03 GB, below the 100 GB budget.

Publication receipt SHA256:
`20f0cdc6b85a308047f1b797669ce8bab039e93f5103343a212af59cf3a4285c`.

## First bounded training stage

`studio-recovery-001` completed one epoch (482 optimizer updates) in about four
minutes on Studio MPS, batch 512, FP32, LR 1e-4, equal anchor/DAgger sampling and
zero additional residual penalty. It stopped at its declared one-epoch review
boundary; its overall configured ceiling is 50 epochs. No new swap was observed.
The original parent tensors remained bitwise unchanged. Actual NAS checkpoint
hashes and a separate strict candidate restoration check passed.

Training/validation teacher waypoint RMSE was 20.01/22.35 cm. Validation drift
from the parent on original anchors was 3.92 cm; validation mixed objective was
0.00858117. These measure supervised behavior and retention, not flight success.
Best checkpoint SHA256:
`a8bc7565dcc7d03e918c35a6ccbcdb10b0fa8cad43b5dd7d5610a54765109c6c`.

The completed comparison flew both policies on the same 40 development courses.
All 80 flight records, logs and checkpoint snapshots were verified locally and
on the NAS, with source and weights unchanged.

| Policy | Successes | Collisions | Boundary exits | Timeouts |
| --- | ---: | ---: | ---: | ---: |
| Original planner | 34/40 | 5 | 1 | 0 |
| First action-memory epoch | 17/40 | 7 | 10 | 6 |

Fifteen courses succeeded for both; 19 succeeded only for the parent, two only
for the candidate, and four failed for both. This candidate regressed and is
not promoted. The private current-run dashboard publishes these actual
development results; no reserved final-test courses were consumed.

## Action-matched retention correction

The first objective had a concrete coverage gap: all legacy anchor observations
used zero action history with availability zero, while actual flights have
available actions after the first observation. The memory head can distinguish
these input domains. Small error on the legacy anchors therefore does not bound
its changes on real flight histories. Actual validation DAgger parent drift was
14.63 cm, much larger than the legacy-anchor 3.92 cm. This gap is a plausible
mechanism, not proven to be the sole cause of the regression.

The next bounded experiment adds action-matched retention from 29 existing
successful original-policy flights: 10,313 observations across all 20 families.
Their actual action history and contiguous observations will be preserved.
All 10,313 finite observations can receive parent-prediction retention targets.
Of these, 1,093 have no valid new-teacher label; those teacher labels remain
masked in DAgger. This is a distinct supervision source, not permission to
reuse invalid teacher labels. Both original and derived mask identities are
recorded.
The proposed training mix is 25% legacy anchors, 25% action-matched retention,
and 50% verified DAgger. The original DAgger rows remain available; overlapping
training views intentionally regularize the same states toward both the parent
and teacher rather than masquerading as independent observations. Validation
groups remain separate. This view requires no new raw data or image encoding.
The epoch stays fixed at 246,325 samples and 482 optimizer updates so adding a
view does not silently lengthen training. Episode balancing makes the local
retention weight on these 29 flights stronger than the global mixture alone
suggests; realized per-episode sampling counts must be recorded.

The original planner remains selected. Do not continue the failed objective
unchanged for 50 epochs or describe a longer memory as a demonstrated fix.

The retention implementation and integrated checks passed, including 175 focused
tests before the final SMB compatibility fix and 42 mirror/trainer checks after
that fix. Actual Studio verification confirmed all 29 retained payloads alias
existing arrays, all masks and splits remain unchanged, and epoch quotas are
61,581 legacy anchors, 61,581 action-matched retention samples and 123,163 DAgger
samples. No new image encoding or raw collection was needed.

View SHA256:
`8bbd8931ed661319b265dad8c70a907d9ed7a048dc3f2cfcdd186a8ccb6a338b`.
Its canonical NAS/private-HF metadata release is
`e1d9b69581d5f7ba226a34fda644e44e4fbb148c4520d82d05b935fc3a4210dd`
under `datasets/views/action-matched-retention-001`: three files totaling 73,648
bytes, all restored and verified. The original raw release is referenced rather
than duplicated. This view was produced at `cbdb1d82`; the consumer's storage-only
compatibility fix leaves its source-bound data files unchanged.

The revised Studio MPS preflight again matched three updates plus NAS-restored
two updates exactly against five uninterrupted updates. Initial trainable
weights matched the first pilot's fingerprint, so the retention experiment starts
from the same model initialization. The actual NAS probe verified an SMB-compatible
exclusive-create protocol, conflicting-file preservation and owned-partial resume.
The earlier unsupported exclusive-rename probe is preserved and made no GPU updates.

The new pilot uses pinned source
`19abd25746bddac31eb168e27abe58dbf5d56df9` in a separate checkout. It starts fresh
from the original parent, with the same architecture, context, learning rate,
batch size and 482 updates, and stops after one epoch for a matched flight test.
Its outcome must be recorded before recommending further training.

The revised pilot `studio-retention-001` completed one epoch in 248.63 seconds,
with 482 updates and no new swap, then stopped. Ordinary NAS checkpoints and the
immutable epoch version were verified. Candidate SHA256:
`c7e8e95839d217d15bd765b3912cb4485dacf33d3a0680216c0dce8aa0018c12`.
Validation teacher waypoint RMSE was 23.43 cm; parent drift on legacy anchors was
4.44 cm and on actual-action DAgger windows was 13.80 cm. Retention-training drift
was 4.42 cm. These distributions must not be conflated.

| Policy, same 40 development courses | Successes | Collisions | Boundary exits | Timeouts |
| --- | ---: | ---: | ---: | ---: |
| Original planner, rechecked | 34/40 | 5 | 1 | 0 |
| Action-matched retention pilot | 15/40 | 8 | 15 | 2 |

All 80 flights completed in 505.37 seconds, with unchanged source/checkpoints and
verified reports. The retention change did not improve navigation over the first
pilot or the original. Neither memory candidate is promoted, and these results
do not justify a 50- or 100-epoch run with the current objective.

A separate diagnostic freezes eight parent-success/candidate-failure courses
before evaluating shorter context and zeroed action history. It reuses normal
flight records as controls. Because courses are selected for failure, its results
are dependency diagnostics, not a new general success estimate or a promotion
test. Final-test seeds remain unused.

All 16 diagnostic flights completed in 108.03 seconds with unchanged source and
checkpoint and no new swap. Shortening context to 16 observations rescued only
650050 (sparse forest, timeout); zeroing command history rescued only 650054
(mixed columns, collision). Each mode scored 1/8 on this failure-selected set;
the normal candidate controls were 0/8 and parent controls 8/8 by construction.
Neither is a broad remedy. The private dashboard retains the normal 40-course
result; diagnostic rates do not replace it.

Three instrumented candidate replays (650040, 650043, 650050) then reproduced
their saved outcomes and terminal times exactly. The original parent was also
evaluated on each candidate observation as a shadow prediction, not as a claim
that it could recover from those states. No new parent flights were required.

The two destination failures reached 31.3 cm and 28.2 cm from the goal, outside
the 22 cm success radius. At some of these states the residual changed a
toward-goal parent prediction into an away-from-goal target. In 650050 at 36.5 s,
the first candidate offset was only 5.86 cm long, so the tracker's existing
8 cm skip rule selected the second offset, approximately (-22.7, -8.4) cm,
while the goal displacement was (+27.9, +4.5) cm. Thus waypoint consistency and
the tracker's selection rule matter, not just first-waypoint RMSE. In the
collision case, a same-state parent selected segment was clear while the
candidate selected segment was not at 32.9 s. Geometry was used only for this
post-hoc diagnostic, never as a student input.

A bounded CPU-only count of the actual epoch sampler found 5,067/246,325
samples (2.06%) within 0.5 m, 12,665 (5.14%) within 1 m, and 25,446 (10.33%)
within 2 m of the goal. No rows are inside the success radius because collection
stops there. Near-goal rows were not removed by invalid-label masks. The teacher
correctly truncates waypoints at the destination; no unit/frame mismatch or
deliberate teacher overshoot was found. These counts alone do not prove the
sampling distribution causes the failure.

One epoch cannot rule out undertraining or an early nonmonotonic regression.
The next bounded test therefore continued the identical recipe for two more
epochs, preserving epoch 1, with both later checkpoints checked on these same
three consumed development cases. It changed neither the CNN, loss, sampling,
nor controller; these cases alone cannot establish general performance. A 100-epoch
run remains conditional on actual navigation evidence.

The unchanged continuation completed epochs 2 and 3 in 484.18 seconds (964 new
updates), then stopped. No new swap occurred, the frozen parent stayed identical,
and the epoch-1 checkpoint was preserved. Both later epoch-latest snapshots were
hash-verified against NAS. These are the checkpoints actually saved at each
epoch, rather than an older file merely named `best`.

| Epoch | Train objective | Validation objective | Teacher waypoint RMSE | Legacy parent drift | Actual-action DAgger parent drift |
| --- | ---: | ---: | ---: | ---: | ---: |
| 1 | 0.007125 | 0.009475 | 23.43 cm | 4.44 cm | 13.80 cm |
| 2 | 0.002754 | 0.008906 | 22.77 cm | 4.00 cm | 14.40 cm |
| 3 | 0.002133 | 0.008701 | 22.55 cm | 3.66 cm | 14.33 cm |

Epoch-2 SHA256: `2a6dedebe5269d031d84943b7063862cf9a70cd965a6011eeae6fca562a3c3cc`.
Epoch-3 SHA256: `9161f64e76cd8397002b59ed376690a17e32d4d0a1af8c066e7e310e972e5e23`.
Epoch 3 was selected by lower validation objective before a subsequent full
40-course development comparison. Lower loss alone is not a flight improvement.

The six targeted flights finished in 66.01 seconds on MPS with unchanged source
and checkpoints. Epoch 2 solved orchard_rows 650040 and sparse_forest 650050,
but still collided in alternating_gates 650043. Epoch 3 retained the sparse-forest
success but lost the orchard success to a boundary exit; its sampled closest
approach was 23.86 cm, just outside the 22 cm success radius. At that closest
observation both parent shadow and candidate pointed away, so this later failure
cannot be attributed solely to a large instantaneous residual. The gate collision
persisted. This is improvement on some selected failures, not a monotonically
improving policy or a new general success estimate.

The subsequent normal 40-course development comparison completed in 418.91
seconds. Only the 40 epoch-3 candidate flights were new; the unchanged parent's
40 verified control records were reused. The candidate was selected by validation
objective before these flights, not by inspecting their outcomes.

| Policy | Successes | Collisions | Boundary exits | Timeouts |
| --- | ---: | ---: | ---: | ---: |
| Original parent control | 34/40 (85%) | 5 | 1 | 0 |
| Retention epoch 1 | 15/40 (37.5%) | 8 | 15 | 2 |
| Retention epoch 3 | 23/40 (57.5%) | 5 | 9 | 3 |

Additional fitting improved the new policy by eight successes (20 percentage
points) on this development set: thirteen previously failed courses were rescued
and five previous successes were lost. It still trails the parent by eleven
successes. This rules out calling the extra epochs ineffective; it does not
establish that a 100-epoch continuation or a replacement CNN will surpass the
parent. The original remains selected. That review stage stopped at epoch 3 and
after the declared evaluations, with no final held-out evaluation launched.
The next experiment should distinguish continued fitting from targeted
near-goal/recovery supervision, retaining original skills and checking actual
flight outcomes. The architecture feasibility report remains a research review,
not a tested replacement model.

The dashboard now shows the complete epoch-3 development evaluation (57.5%
success, 12.5% collision), with the parent's 85% comparison separately recorded.
The prior epoch-1 evaluation was archived rather than deleted. All candidate and
reused-parent flight reports were verified against NAS; no new swap occurred.

The user subsequently authorized repeated reviewed five-epoch blocks and fresh
scene challenges. Epochs 4–8 completed in 1,198 seconds with no new swap and all
epoch snapshots verified against NAS. Epoch-8 training objective was 0.001096;
validation objective was 0.009085, above epoch 3's 0.008701. The latest and best
validation checkpoints therefore remain distinct. A separate 48-case suite adds
new layouts, reflections and color palettes; all 48 privileged expert flights
passed. The first learned-policy comparison is running, with the original,
epoch 8 and validation-best epoch 3 frozen before results. See
[the active campaign](ACTIVE_TRAINING_CAMPAIGN.md) for live paths and the recurring
follow-up. Roughly 40/48 is a milestone, not an automatic cutoff; fresh final
scenes remain reserved to check generalization after development improves.

The trainer has a 50-epoch ceiling and at most five additional completed epochs
per invocation. Start with a bounded stage, then compare actual learned-policy
flights against the unchanged parent on fixed development scenes. Select using
successes, collisions, boundary exits and timeouts, not supervised loss alone.
Do not automatically spend the whole budget on a regressing candidate.

Development scenes 650040–650079 are for this round's comparisons. Historical
tests 700000–700119 are consumed evidence. Scenes 700120–700159 are reserved for
one final selected-candidate comparison, with 700160–700199 still reserved.
History truncation and action-history removal are dependency probes; evaluate
them separately from normal flight scores.

Data and checkpoints stay out of Git. Dataset versions are published directly
from the Studio to the mounted NAS and the existing private Hugging Face bucket,
with hashes and completion markers. Collection and training use separate pinned
source checkouts: collection/cache source
`c9d2ab67f26a42e1ccee50f7ac76e2b9e3b48008`, training/evaluation source
`788fa50ac864cb8b644ae2f74f2212d79cf5209c` for the first pilot and
`19abd25746bddac31eb168e27abe58dbf5d56df9` for retention. Later documentation commits do not
change those running checkouts or exact-resume identities. The dashboard remains
private and read-only.
