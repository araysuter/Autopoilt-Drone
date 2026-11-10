# Recovery accuracy sweep and memory correction

The recovery run stopped during epoch26 backpropagation at the configured MPS
memory cap (18.14GiB), after complete epoch25 evaluation and NAS mirroring. It
did not finish its50epoch target or reach its eight-hour wall budget. Preserve
its pinned source, failed status and all checkpoints.

The best completed DEVELOPMENT checkpoint remains epoch10: index48.55/100,
5/20 full routes and40/40 recovery starts, with9collisions and6timeouts. Epoch25
has4/20 full routes,40/40 recovery,11collisions and5timeouts. Later command-error
improvement therefore does not establish monotonic flight improvement. Persistent
navigation failures include collisions while advancing and almost-zero commands
with23–50cm of observable goal error. Recovery starts and full-route completion
must remain separately reported.

## Fixed experiment

The user authorized accuracy-focused comparisons, lower learning rates, changed
data balance and new teaching examples, followed by about50additional epochs.
Keep the model, sensors, action semantics and existing full60 DEVELOPMENT suite.
All arms fork from the same hash-verified recovery epoch10 model, AdamW moments
and RNG; the new schedule/source/recipe are explicitly recorded. This is a new
stateful fork, not an exact resume of the old source. Within an arm preserve exact
optimizer/RNG/schedule resumes and once-per-epoch verified NAS versions.

| Arm | Single changed factor |
|---|---|
| control | Parent learning rates; existing teaching mixture |
| gentle_lr | Both learning rates multiplied by0.25 |
| turn_finish_balance | 2:1 within-chunk weights for expert turns or nonzero near-goal corrections |
| hardcase_data | Replace one baseline per family with a new full-history learner/expert flight |

Run five epochs per arm, then compare actual full60 flight results. Report actual
frames and updates: the new-data arm retains160flights but can have different
flight lengths; equal epochs do not mean equal sample exposure. All arms use
the same validation pool: existing validation plus the new held-out hardcases.
Never train on development or reserved final layouts. Weights are normalized by their sum within each logical chunk: this changes
relative emphasis in mixed chunks; an all-critical chunk has the same scale as
the control. No blind combination of winning factors: an untested combination
is a new hypothesis.

Continuation selection considers the unchanged original parent too. A clear
candidate improves the registered index, reaches at least6/20 full routes,
preserves40/40 recovery and has at most9baseline collisions. A separately pinned,
bounded supervisor reviews all four completed pilots against these registered
criteria before continuing a selected arm toward50additional epochs (the selected
five-epoch pilot counts toward that target). It rechecks source and checkpoint
identity, local/NAS hashes, finite metrics, zero new swap and complete full60
results. Rank eligible arms by index, then fewer baseline collisions, then fixed
arm order. Record and mirror the complete decision before launching an exact
within-arm resume under the original campaign deadline. If every candidate
regresses, preserve the parent and diagnose instead of automatically choosing
the least-bad new weights. This small fixed development set is screening evidence,
not a generalization guarantee; reserve fresh confirmation for a stable candidate.

## New teaching data and memory implementation

Register20new training layouts in1880000–1880019 and20validation layouts in
1890000–1890019, one per family. Protect all earlier splits, including187xxxx
reserved final scenes. The pinned epoch10 policy begins at the true route start
and carries its GRU history continuously. The expert labels its actual states
and takes over on insufficient clearance, near-goal stalling, or the bounded
student prefix limit. Only physically completed stop-and-hold flights qualify;
all failures remain recorded. Privileged geometry is teacher/diagnostic-only.

Use effective batch2, chunk128, with one flight per forward/backward microbatch
and one accumulated optimizer update per logical chunk. The denominator covers
all valid frames (or explicit frame weights) across both flights. Keep all model
weights trainable, BatchNorm statistics frozen, the MPS memory cap and no-new-swap
guard. CPU equivalence tests and real Studio MPS resume/update probes are required.
This correction reduces peak activation memory; it is not a throughput sweep.

Serialize all GPU workloads on Studio MPS. Keep active source pinned, large data
in excluded local storage, complete datasets/checkpoints on mounted NAS, and
selective private HF publications within100GB. Uploads do not gate compute.

## Qualified data and launch evidence

The new corpus contains20training flights /16,785frames and20validation flights /
16,404frames. All40 complete expert-assisted stopped-goal qualification. Total
33,189new paired samples supplement the unchanged base corpus; each arm uses its
registered subset and the same common validation pool. Complete NAS file hashes
and private Hugging Face payload readback hashes passed. The HF supplement uses
an immutable version and a distinct current pointer, without duplicating the base
archives. Publication completed without stopping the learner.

The implementation passed51focused CPU tests on Studio. A real MPS file-resume
and accumulated-update probe passed with stable approximately7GB driver memory
over three short evaluation/training cycles, with no new swap. This is a short
mechanical qualification, not a guarantee of full-run memory stability or improved
navigation. The initial control pilot started on Studio MPS; actual flight results
remain pending and must not be inferred from command loss.
