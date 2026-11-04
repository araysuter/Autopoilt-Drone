# Active simulator navigation campaign

Updated 2026-11-03. The user explicitly authorized repeated, reviewed five-epoch
blocks, scene preparation in parallel, and a recurring follow-up in this chat.
Their suggested 40/48 successes is a rough milestone, not an exact stopping rule.
Aim for strong performance across scene types, then challenge a frozen candidate
on fresh layouts and appearances. Do not promise perfect navigation.

## Current control and learner

- Selected original control: epoch 98, SHA256
  `4c00761799d5dd8f5bad4cea8f8906fadb604232a90e2ddd490b63aa77f6aefd`.
- Experimental learner: `studio-retention-001`, action-history memory with the
  existing MobileNet backbone, context 128. Epoch 3 latest SHA256
  `9161f64e76cd8397002b59ed376690a17e32d4d0a1af8c066e7e310e972e5e23`.
- Last complete development comparison: original 34/40; learner epoch 1 15/40,
  epoch 3 23/40. Epoch 3 had 5 collisions, 9 boundary exits and 3 timeouts.
  These are consumed development scenes, not unseen final results.
- Studio checkout: `/Users/generator/ai/drone-retention-train`, pinned commit
  `19abd25746bddac31eb168e27abe58dbf5d56df9`. Do not update this checkout while
  training or use a documentation commit as a new exact-resume identity.
- Run directory: `/Users/generator/ai/drone-retention-train/runs/studio-retention-001`.
  The trainer requires `--resume` to reference the ordinary checkpoint inside
  this run directory. Verify it against the immutable epoch snapshot first.
  Resume model, optimizer, counters and all RNG states; no weight-only restart.
- Initial new block: epochs 4 through 8, same data, architecture, optimizer and
  sampling, at most 1,800 seconds. It completed at 22:30:19 UTC in 1,198 seconds,
  adding 2,410 updates without new swap. Every epoch was verified against NAS.
  Review the new flight comparison before another block.
- Actual device must be Studio PyTorch MPS with fallback disabled. No Ubuntu or
  CPU training. Stop and diagnose new swap growth, nonfinite values or failed
  provenance checks. Existing swap usage alone is not new growth.

## Monitoring and ownership

Use Tailscale SSH: `/Applications/Tailscale.app/Contents/MacOS/Tailscale ssh
generator@generator`. Check live processes and detached sessions before starting
anything. Do not duplicate a healthy learner or evaluator. Keep unrelated AI,
SMI and other services intact. Scene/source preparation can proceed during
training; GPU evaluation waits until training ends.

Heartbeat ID: `drone-training-progress`, attached to this chat every 15 minutes.
Use the Codex automation tool to update or pause it. Check this document, the
latest runtime handoff and actual processes at each wakeup. Remain quiet when
nothing meaningful changed. Report block completion, meaningful improvement,
failure, or a required decision. The user has authorized continued blocks;
do not ask again for routine continuation within this scope.

The earlier two-epoch handoff is
`.runtime/retention-round-001/continuation-epochs002-003/compact-proof.json`.
The epochs 4–8 block started at 2026-11-03 22:10:22 UTC with learner PID 96429
and coordinator PID 96426. Its Studio handoff is
`/Users/generator/ai/drone-retention-train/.runtime/retention-round-001/block-004-008-attempt002/`:
`launch.json`, `command.json`, `coordinator.py`, and eventual `proof.json`.
These PIDs are historical launch identifiers; check actual live status before
acting. An earlier archived-path resume attempt was rejected before any updates;
its log is preserved. Attempt 2 uses the verified ordinary run checkpoint.
The isolated evaluation checkout is `/Users/generator/ai/drone-novel-eval`, pinned
to `efd626b939d2c030c03fbbf740ba51ee1dc9c981`. Its training-bound base source files
were verified byte-identical to source 19. Local combined evaluator/dashboard
checks passed: 64 tests. The private dashboard now runs from this checkout while
reading the existing learner's run directory; this did not change learner source.

Canonical protocol directory:
`/Users/generator/ai/drone-novel-eval/.runtime/novel48-v1`.
Its registration binds `development-manifest.json`, the unopened
`held_out-manifest.json`, and historical exclusions (1,743 excluded seeds from
16 checkpoint/cache/ledger/teacher references). CPU physical expert qualification
completed with 48/48 successes and no collisions or boundary exits. Its report
SHA256 is `ae0c56627224fd48abdeda47007b3e2d0055859eb2f3ebf5c85ca1caf1a345f6`.
This is an expert preview, not a learned-policy result. Final geometry remains
unopened.

The first new-scene comparison is authorized after learner completion and
successful qualification: original parent, actual epoch-8 latest, and the best
validation checkpoint if its model differs. Freeze all identities before any
student results. Up to four concurrent MPS workers; 144 flights/2,400 seconds
for three policies or 96/1,800 for two. Cache the parent's 48 controls only with
exact suite/loader/source/settings identity. The existing 34/40 controls are
not controls for the new suite. Preparation source and command notes are in
`.runtime/novel48-evaluation-prep/`.
See [the protocol](NOVEL_SCENE_PROTOCOL.md) for CLI and final-freeze details.

### Latest runtime pipeline state

Source pipeline committed at2dd4cff6c2fd9c37866cda0a05fb7c2a812b6e0d
(tree715989b157b7eee3c42b71686da70d1d3b7c82ab); root83combined tests passed.
Collector stays pinned1cc0f1f6 in /Users/generator/ai/drone-material-collect.
New learner/cache checkout /Users/generator/ai/drone-material-train stays2dd4.
No edits to either pinned source checkout.

Actual two-flight preflight passed21.51sec, one train+one validation, both
student successes; all15arrays/realRGB/labels/actions validated, no new swap.
Full reservation union1838seeds excludes840/940 pilot blocks. Runtime:
drone-material-collect/.runtime/material-pilot-001/preflight-001.
Raw manifests: drone-material-collect/datasets/material-pilot-001/
train/manifest.json and validation/manifest.json. Both collecting after preflight.

Standing root execution authorization and GPU ownership sequence:
1. sequence_data actualMPS feature probe PASSED2.68sec, errors3.58e-6/3.22e-6,
   no swap; verifiedNAScopies. GPUreleased tocollector. Proof at
   drone-material-train/.runtime/appearance-round-001/encoder-preflight-001/proof.json.
2. eval_audit full60 continuation LAUNCHED tmux drone-material-collection-001,
   remaining39train+19val, one worker,900sec overall collection cap/no retries.
   Runtime drone-material-collect/.runtime/material-pilot-001/collection-001.
   Root reviewedpreflight/probe. Preserve failures/partialstatus; NAS copies.
3. On full60verified+GPUrelease, sequence_data builds realRGB MPS caches
   with600sec helper cap, livefeatureparity, verifiedNAS backup.
4. temporal_training binds finalsidecar/proofhashes, then runs5update
   MPS/NASrestore/exact3+2vs5 smoke, freshoriginquotas. Root authorizedsmoke.
5. Root conditionally authorized freshoneepoch900sec pilot after ALLsmoke
   gates PASS and independent failure_code_review reads actualproof and confirms
   exactNASrestore3+2vs5, epoch0parentparity, finite/source/no-swap. SendPASS
   directlytemporal_training; no needwaitrootnextwake. Stoponanyfailure.
   No further epochs or promotion authorized without outcome review.
No overlapping GPUjobs; agents coordinate ownership. Never duplicate stages.

Runtime helper handoffs locally:
.runtime/material-cache-handoff/encode-material-pilot.py
.runtime/appearance-round-001/learner-preparation-001/HANDOFF.json
memory_model prepares explicitnewloader registered noveldevelopment comparison
on sameconsumed48descriptors, freshoriginalcontrols preferred; noGPUyet.
NewV3reader source checks are accepted; oldcanonicalregistration must not be
silentlyused withchangedsource. Final970 geometry remainsunopened.

### Live implementation handoff after user Continue

Collector-only source committed and published at1cc0f1f6ddc18c8f96893a8eedb1f16fdab8e01c
(tree6663c2db03e8355dd7d903c3f34a381ba2de83ce). eval_audit owns separate Studio
checkout drone-material-collect and a two-flight MPS preflight with source,
reservation, teacher and RGB/15-array checks. Do not duplicate its job. Full60
collection waits for root review of preflight; planned40train and20validation,
seeds840000..39/940000..19 require audited exclusion union. One worker,900sec
collection cap; incomplete manifests remain incomplete, never relabeled.

Root combined47tests passed; reviewer accepted collector and cache/sampler/trainer.
sequence_data finalizes full producer/cache integration and runtime encoding commands.
memory_model finalizes strictV3 evaluator reader/tests, noGPU. temporal_training
prepares runtime-only5update MPS/resume proof and fresh1epoch command, noGPU yet.
Commit final training source before new learner checkout; no edits to pinned jobs.
The GitHub transient update_ref error recovered; current branch head above.

### Current next step: training-only appearance pilot

The paired appearance diagnostic is COMPLETE, 12/12 once, in 81.21 seconds.
Original colors: 9 successes, 2 collisions, 1 boundary exit, zero timeouts.
Same layouts with shifted colors: 3 successes, 6 collisions, 3 boundary exits.
Seven original-only successes, one shifted-only, two both-success, two both-fail.
This supports appearance sensitivity on the twelve base/unreflected cases;
it does not isolate the memory-training regression or explain the entire48.
Studio source0015a5026960bd62af0e98a0d5036ef7c910ae65 remains unchanged.
Report SHA2566c48569ccb17b732b9a242e0d2a1f03985e502bcd84c023918c81316048e4521.
Runtime: /Users/generator/ai/drone-appearance-eval/.runtime/appearance-control-001/
Read exit-status.json/runtime-handoff.json, not the stale11/12 progress snapshot.
NAS recovery-round-002/appearance-control-001 contains verified report/provenance.
No swap growth; worker exited. No new training has started.

Root authorized a SMALL appearance-data pilot after this evidence. Active agents:
- eval_audit: versioned training-only material recipe/environment/collection,
  fresh disjoint training and validation geometry,20families, bounded pilot.
- sequence_data: actual changed RGB encoding and narrow explicit cache metadata
  compatibility; never relabel old features as color augmentation.
- temporal_training: implement minimal explicit old/new DAgger origin quotas
  in sampler/trainer, coordinated with sequence_data, plus tests; no GPU yet.
- failure_code_review: review new data/cache boundaries before deployment.

Do not duplicate these tasks. Code remains local until reviewed and committed
through GitHub plugin, then direct Studio deployment to a new pinned checkout.
Existing frozen caches cannot learn unseen pixel appearances by more epochs.
Preserve original-skill retention; new material values must not copy evaluation
palettes. All views of one geometry stay in one split. Do not train on960/970.
A new run/data identity is required. No gated architecture change in this first
appearance-only pilot; residual regression remains a separate hypothesis.
Selected pilot: fresh zero-residual head, same original parent/context128,
seed17; fresh optimizer/RNG/run identity. Sample .25 legacy parent anchors,
.25 actual-action retention, .25 old DAgger, .25 new appearance DAgger.
Fixed246325samples/482updates, batch512/LR1e-4, one bounded epoch with flight
checks before extension. New appearance targets use canonical teacher, never
distill parent failures on new colors. Architecture/gating unchanged.
GitHub source head still0015a502. Docs-only commit4112cd7c4f8d28c80ce724d1280e6ee51d96ee9d
(tree6801e80dc713374adc9476356dcbd2633212d71e) exists, but two update_ref calls
failed with transient GraphQL errors. Recheck actual head before publishing;
local handoff is newer than that orphan commit. No CLI push fallback.
Full novel results are verified onNAS and published separately to dashboard;
legacy40 remains unchanged. Completed proof:
.runtime/novel48-evaluation-prep/deployment-efd626b/completed/completion-handoff.json.

### Completed novel comparison and appearance diagnosis

The full comparison completed in 1,215 seconds with zero new swapouts. All three
roles completed 48 courses. Epoch 8: 0 successes, 20 collisions, 16 boundary exits,
12 timeouts. Epoch 3: 6 successes, 18 collisions, 10 boundary exits, 14 timeouts.
Original parent: 11 successes, 27 collisions, 10 boundary exits, zero timeouts.
The original remains selected. Do not launch unchanged epoch 9 training based
on falling training loss; closed-loop performance regressed.

The predeclared 12-course original-appearance control is now implemented and
reviewed with no material blockers. Root reran 52 focused tests successfully.
See APPEARANCE_CONTROL_DIAGNOSTIC.md. It uses identical base/unreflected layouts
with original seeded colors; completed shifted-parent outcomes are reused.
Run from a separate pinned checkout after complete benchmark verification,
strict MPS, maximum 600 seconds with a process watchdog. No final scenes open.
The diagnostic has not yet run at this source commit.
The root owns source/deployment; the memory_model agent verifies and publishes
the completed novel summary separately to the existing dashboard run.

The following launch details are history; the 144-flight job is complete.

### Active comparison and next wakeup

The first 144-flight comparison launched detached as coordinator PID 13971,
tmux `novel48-block004-008`. First complete MPS reports from all three roles
passed source/checkpoint/NAS verification. This verifies execution, not successful
navigation: the first course produced two collisions and one timeout.

- Evaluation output:
  `/Users/generator/ai/drone-novel-eval/.runtime/novel48-comparisons/novel48-block-004-008`.
- Live progress: `progress.json` in that directory; wall cap 2,400 seconds.
- Coordinator log:
  `/Users/generator/ai/drone-novel-eval/.runtime/novel48-orchestration/comparison.log`.
- Studio launch handoff:
  `/Users/generator/ai/drone-novel-eval/.runtime/novel48-orchestration/launch-handoff.json`.
- Local handoff:
  `.runtime/novel48-evaluation-prep/deployment-efd626b/launch-handoff.json`, SHA256
  `804896d526a309e4962f8f62c7d4ed7211fb43b788c9476f34d3da9d54ad47fa`.
- Frozen selection plan SHA256:
  `9ffa4c15918e4d7cb4ff27805c0c7f906f5624f64394546ab09b2b776aba11ba`.

Epoch 8 latest is `cefe80fb47c38a3f223ac66da6b5d43305f29a6df007e7a45112cf81f88362e5`.
Validation best remains epoch 3, artifact
`1deb620afcb1e5f57cbc36cb8a79dc12fe69095a075b109bf9846635393edcf7`.
The full immutable paths and all epoch-4–8 proofs are in
`.runtime/retention-round-001/block-004-008-attempt002/handoff.json`.
At the end of this block the ordinary resumable `latest.pt` SHA was
`6df23f126de785b7d27bb8046ac9d833e15d030a4ea55fcb4d39f98d53c39519`.
Ordinary and immutable files can differ in bookkeeping bytes; verify exact
model/optimizer/RNG/identity/counters before resuming rather than requiring their
whole-file hashes to match.

On the next heartbeat, check actual processes and live progress first. If still
healthy, do not duplicate it or start training on the same GPU. On completion,
verify all 48 unique cases per role, merged reports and NAS copies, then publish
the separate `novel-development.json` to the current learner run directory while
preserving legacy `evaluation.json`. The coordinator writes the new summary in
its output directory; publication to the dashboard run is a distinct step.
On partial/failure, preserve reports, inspect the cause and list missing cases;
do not silently extend the cap or retry navigation failures until they succeed.
Then compare latest/best/parent across families and palettes before choosing
the next training block or targeted data intervention. No epoch 9 is running.

At a partial 29/144-flight check, all three policies struggled (latest 0/9,
validation-best 1/9, original 1/11). Counts are unmatched and incomplete; do not
use them as final scores or infer the cause yet. If this persists, continuing
unchanged training alone is not the only hypothesis. A separate appearance
diagnostic is being prepared locally by `eval_audit` and reviewed by
`failure_code_review`: predeclared development indices 0,4,8,...,44, identical
geometry/spawn/state/camera/dynamics, original seeded training appearance instead
of the shifted palette. Reuse the shifted original-parent controls from this
completed benchmark; after it ends and the diagnostic is reviewed, evaluate
12 additional original-parent controls. No diagnostic GPU work may overlap the
current comparison and no active source is modified. Treat this as a conditional
diagnostic, not a fresh test. Use its evidence to distinguish appearance from
layout deficits before choosing new training-only examples/augmentation.

## Scene splits and evidence

Keep the existing 40-course suite (650040–650079) as a retention/development
reference. Preserve the old unused final seeds 700120–700199.

An isolated new evaluation suite is being implemented with 48 development cases
and a separately reserved 48-case fresh confirmation set. Proposed seed blocks
960000–960047 and 970000–970047 require a full lineage/ledger overlap check before
use. New layouts, mirrors and color palettes use explicit versioned descriptors.
Keep physics, camera and student input/action contracts fixed initially. Do not
render or inspect the fresh confirmation scenes before freezing a candidate.
Expert geometry may validate task feasibility but must never enter student inputs.

Repeatedly evaluating the same 48 cases makes them development evidence. Never
train on them or quietly relabel them as untouched tests. Build additional
DAgger training scenes using separate seeds, targeting failure families and
near-goal recovery rather than copying evaluation layouts.

When development performance is strong and stable, freeze checkpoint and
settings before a fresh confirmation set. Compare the original parent on the
same scenes. If that set's failures guide further work, mark it consumed and
reserve a new set for subsequent confirmation. Fresh colors/layouts within
these procedural families are evidence of that kind of generalization, not
proof of arbitrary outdoor or real-flight capability.

## Decisions between blocks

Use actual successes, collisions, boundary exits, timeouts and family-level
retention alongside validation loss. A lower waypoint loss is not sufficient:
epoch 2 rescued a case that epoch 3 subsequently lost. Keep the original control
and prior candidates intact; distinguish the active experiment from a promoted
model and from the dashboard's most recently evaluated checkpoint.

Continue in five-epoch blocks when results justify it. Persistent regressions or
two blocks without improvement call for diagnosis and targeted training-only
DAgger/recovery supervision, not unlimited repetition of the same recipe.
Near-goal path consistency and the controller's 8 cm waypoint skip rule are
measured issues. Larger CNNs remain an untested hypothesis.

Keep each run bounded and retain the current trainer's 50-epoch ceiling until
reviewed explicitly; report any real limit instead of silently changing it.
No exact success count triggers automatic promotion. Strong results on fresh
sets warrant a summary and pause of the heartbeat; unresolved deficits warrant
an evidence-based next experiment or a clear user decision.

## Storage, dashboard and source

Checkpoint once per epoch to verified mounted NAS storage at
`/Volumes/ML_Checkpoints/drone-model`; preserve immutable versions and receipts.
Do not create a local directory pretending to be a missing NAS mount. The NAS
has a 2.5 TB allocation. Hugging Face is limited to 100 GB; publish canonical
iterations selectively and do not make uploads a prerequisite for GPU work.
Datasets/checkpoints download directly on Studio, never through the user's Mac.

The read-only dashboard is `http://100.110.197.4:8765/`, bound to Studio Tailscale.
Show complete normal evaluations with checkpoint and suite identity. Do not
replace full-suite scores with a selected diagnostic subset. Archive old exports.

Use the GitHub plugin for commits, pushes and PR changes. Source branch is
`dagger-recovery-round-002`, draft PR #2, stacked on `memory-context-audit`.
New scene evaluation code belongs in a separate checkout with explicit loader
and adaptation hashes; never weaken checkpoint/source checks to accept it.
Keep datasets, checkpoints, runtime artifacts, credentials and environments out
of Git. NAS history and the active Studio source must remain recoverable.
