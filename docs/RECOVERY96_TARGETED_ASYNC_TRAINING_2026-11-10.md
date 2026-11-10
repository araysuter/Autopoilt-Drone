# Targeted recovery with background flight evaluation

The new simulator-only trainer forks the exact selected turn/finish pilot at
its completed epoch five, SHA256
`b4c3840e7500985bb25192a425f9359c1c0d62ed967b674817cb81c15a3ff0ac`.
Its matched full60 development index is 60.25, with 9/20 navigation goals and
38/40 recovery goals. Old checkpoints, datasets and the recovery-v2 model
contract remain intact. This creates a new trainer contract and run identity,
not a resume of the older data recipe.

The training mix retains every160 original flight and adds20 qualified finish
repair flights and20 qualified wall repair flights. Each complete flight appears
once per epoch. There is no hidden scenario oversampling or use of the failed
hardcase-training replacement. Train/validation seeds cannot overlap. Every
repair flight must match its registered plan, collector source snapshot, causal
payload hashes and physical teacher qualification. Development/final examples
never enter training. Scripted disturbances with expert labels are not DAgger.
The actual completed wall manifest supplies its frame counts; no estimate is
silently accepted as a completed corpus.

All weights train, BatchNorm running statistics stay frozen, and the fork
transfers exact model, AdamW moments and Python/NumPy/Torch/MPS RNG states.
The explicit default learning-rate scale is one quarter of the selected parent's
saved rates: flat for five new epochs, then cosine decay to one tenth of those
scaled rates by epoch50. Data and LR both change, so this is not a data-only
ablation. Logical batch2, microbatch1 and128-frame recurrent chunks preserve
ordered history through each flight. A real file-based all-component update and
exact-resume preflight restores the entry state before learning begins.

Only training flights occupy the bounded uint8 RAM cache. Validation reads one
complete local flight at a time and reports unweighted base80, hard20, finish20
and wall20 cohorts separately. The validation-best pointer uses the shared
base80 cohort; it is separate from the latest and best-flight pointers.

## Evaluation and budget

Every completed epoch is saved locally and SHA256-verified on the mounted NAS
before publishing its receipt. Every fifth checkpoint gets an immutable queue
request with checkpoint, source, data-manifest and learner-identity hashes.
One independent MPS subprocess owns the evaluator model and RNG; it does not
write learner checkpoint files or alter learner RNG. Training continues while
that process runs, subject to the bounded two-snapshot backlog and no-new-swap
guards. Shared GPU work can slow learning. A real concurrent training/evaluation
qualification must record both throughputs, actual updates/flights, memory,
zero new swapouts and exact source hashes before a long launch.

A full60 result becomes selectable only after all registered flights complete,
the checkpoint/source/result hashes match and its identical terminal receipt
and result are durable on NAS. Partial, invalid, crashed or budget-aborted
results have no completed score. The existing60.25parent selection remains
until a new complete verified result strictly exceeds it. The immutable parent
reference stays available even after a better child is selected.

The new run is bounded by50epochs and28800cumulative seconds including final
queue draining. At most one evaluator runs. Two consecutive completed five-epoch
blocks that each fall strictly more than10index points below the parent and
reach at most5/20navigation goals stop further learning for review. The score
comparison uses normalized0.6025 and a0.10difference, not mixed percentage units.
Every review is recorded; exact equality at50.25does not trigger that guard.

## Shutdown, restart and dashboard

SIGINT/SIGTERM stops the owned evaluator, preserves partial output and terminal
receipts, releases the trainer lock, and leaves the latest completed epoch
available for exact learning-state resume. A normal resume requires identical
source/data/recipe identity and the exact latest checkpoint with verified NAS
receipt. Queued requests and complete results can be reused. Failed or aborted
requests require explicit review; they are not silently replayed or overwritten.
A running orphan or live foreign worker lock is left unchanged for PID review.
A stale lock is removed automatically only when the recorded PID is proven
absent, and that cleanup gets its own record.

`scripts/recovery96-targeted-dashboard.py --root RUN_ROOT` is a separate
read-only server for the new current run; it does not modify the older running
dashboard checkout. It binds only to loopback or a permitted Tailscale address.
`/api/status` reports training epoch, evaluating epoch, latest complete evaluation,
queue state and per-cohort loss separately. Scores require complete verified
queue evidence; pending and failed results display no score. Runtime paths are
redacted and no mutation endpoint exists. The launch owner switches services
only after reviewing the source and actual runtime artifacts.

## Validation scope

Nineteen focused CPU tests cover exact best-parent transfer, optimizer/RNG
file resume, all-component updates, qualification admission, manifest/source
and seed protection, one-pass exposure, normalized regression thresholds,
immutable queue identity, successful full60 verification, partial/tampered
rejection, crash/shutdown/orphan/stale-lock behavior, bounded concurrency and
independent dashboard progress. These tests establish software contracts.
Actual Studio MPS concurrency, completed corpus admission and autonomous flight
accuracy require their separate runtime receipts before launch or promotion.
