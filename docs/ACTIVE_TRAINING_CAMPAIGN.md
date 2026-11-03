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
  sampling, at most 1,800 seconds. Previous timing is about four minutes per epoch.
  Preserve every completed epoch and review flight results before the next block.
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
Novel-scene suite references will be recorded once their identities are verified.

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
