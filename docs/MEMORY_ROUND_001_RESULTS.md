# Memory and direct-weight-edit experiment

This is a simulator-only experiment. The original selected planner remains
unchanged; these results do not establish real-flight capability.

## Audited data and memory pilot

The immutable audit retains 381,624 observations and permits 364,080 target
labels. It additionally quarantines 3,790 recovery labels dependent on hidden
expert route state. This is a plausible ambiguity, not a proven cause of the
earlier regression. Raw data and the audit view are preserved on NAS and in the
private HF bucket.

The new model uses 16 consecutive observations at 10 Hz (1.5 seconds of history).
It freezes the original MobileNet planner and trains a 256-unit GRU memory head
to adjust its waypoint predictions. Five MPS epochs completed in 282.55 seconds
with no new swap. Best validation MSE was 0.00300321 at epoch 4. Checkpoints and
reports were hash-verified on the mounted NAS.

The untouched memory model did not improve closed-loop development navigation:
23/40 successful flights versus the original's 30/40. Supervised loss must not
be interpreted as a navigation improvement.

## Ten direct edits

Each candidate independently scales only the trained memory head's final
`residual.weight` and `residual.bias`; all other tensors are bitwise unchanged.
These are controlled attenuation edits, not arbitrary neuron manipulation or
a replication of the linked article's mechanistic interventions.

The sweep ran 440 new flights and reused 40 verified control records, producing
480 records across 40 identical development courses. It took 1,154.24 seconds.
Ranking was declared before evaluation: more successes, then fewer collisions,
then fewer timeouts. No fresh-test results were used to select the scale.

| Memory correction strength | Success / 40 | Collisions | Timeouts |
|---|---:|---:|---:|
| Original planner | 30 | 6 | 0 |
| 0% control | 30 | 6 | 0 |
| **10%** | **35** | **5** | **0** |
| 20% | 27 | 11 | 0 |
| 30% | 28 | 9 | 0 |
| 40% | 28 | 10 | 0 |
| 50% | 29 | 11 | 0 |
| 60% | 26 | 11 | 3 |
| 70% | 23 | 9 | 5 |
| 80% | 23 | 7 | 6 |
| 90% | 26 | 8 | 6 |
| Unedited memory (100%) | 23 | 11 | 3 |

Counts omit out-of-bounds failures, which are preserved in the full reports.
The 0% control matched the original's outcomes, steps and final distances on all
40 courses. The 10% edit fixed six parent failures and introduced one failure.
Gains occurred in wide slalom, double chicane, central islands, paired boulders,
warehouse aisles and side switch; the new failure was an offset corridor.
These are individual layouts, not family-wide guarantees.

The selected edit changes 2,313 of 6,333,506 parameters. Selected checkpoint SHA256:
`134cc3350c342e6f3e5f2ac7cafdcf5324d434deb70ecbb7ab5cc6518f22c004`.
Original planner SHA256:
`4c00761799d5dd8f5bad4cea8f8906fadb604232a90e2ddd490b63aa77f6aefd`.

## Separate confirmation

The earlier 50% pilot scored 29/40 versus the original's 35/40 on seeds
700000–700039, so it was not promoted. Those courses are consumed evidence.
The ten-edit winner was frozen before comparison on new seeds 700040–700079.
It completed **33/40 flights versus the original's 31/40**, with four collisions
each, three versus five boundary exits, and no timeouts. Paired outcomes were
four fixed failures and two new failures. The complete 80-flight confirmation
finished in 195.45 seconds, with source/checkpoint checks and NAS hashes verified.
This is a modest two-flight improvement on a small simulator sample, not a
statistically established general improvement.

## Bounded follow-on training

The confirmation met the declared gate of higher success without increased
collisions. A new five-epoch MPS trial started from the selected 10% edit with a
fresh optimizer/RNG, LR 1e-5, batch 512 and the same audited 75/25 data mixture.
The total stage is capped at 30 minutes including startup and shutdown. It
records all consumed confirmation seeds 700000–700079 in its immutable ledger.
All five epochs completed in 287.21 seconds with zero new swapouts, unchanged
frozen parent tensors and verified NAS copies. Validation selected epoch 4
(MSE 0.00322562), SHA256
`4b63b6f2495a77b5400bc261ee6b422f36a80cebd0879ca58fec9fb887457d4d`.
It was frozen before comparing the original, pre-training edit and trained
continuation on new courses 700080–700119. All 120 flights completed, with source,
checkpoint and NAS checks passing, in about 6 minutes 11 seconds.

| Policy on final 40 fresh courses | Successes | Collisions | Timeouts |
|---|---:|---:|---:|
| Original planner | 31 | 6 | 0 |
| Fixed 10% edit | 31 | 7 | 0 |
| Five-epoch continuation | 29 | 5 | 5 |

The continuation did not improve success and introduced timeouts. Across both
fresh 40-course comparisons, the unchanged 10% edit scored 64/80 successes and
11 collisions versus the original's 62/80 and 10 collisions. This small success
gain with an additional collision does not establish a clear overall improvement.
**Keep the original as the main checkpoint; preserve both candidates as
experiments. No model was automatically promoted and no further training starts.**

The result suggests investigating supervision and closed-loop training/selection
before a longer run. It does not prove that memory is unhelpful, that model size
is sufficient, or that any particular neuron caused the behavior. The tested
memory, training recipe and attenuation family are limited interventions.

Seeds 700000–700119 are now consumed evaluation evidence. Future experiments
must carry that usage forward in a new immutable ledger; they must not relabel
these courses as unseen tests.

## Validation and reproducibility

- Full local suite: 406 passed, one skipped before the final additional lineage
  tests; final trainer/model/data/evaluator/editor/dashboard suite: 96 passed on
  Studio. The subsequent dashboard-label tests passed 16/16 and editor tests 10/10.
- Actual MPS forward/backward, unchanged frozen weights, exact model/optimizer
  resume equivalence, RAM cache parity, no-new-swap checks, and NAS hashes passed.
- New training can initialize from an edited checkpoint with fresh optimizer,
  RNG and counters. Evaluation-only edits remain invalid for exact `--resume`.
  Initializer and evaluation-ledger files are hashed and checked again on resume.
- Recursive ancestry prevents prior training scenes entering validation and
  prior validation/evaluation scenes entering training.
- Source, runtime coordinator, per-flight results, ten candidate checkpoints,
  edit deltas and selection ledger are versioned on NAS. Raw datasets and the
  immutable audit view also have verified private HF copies.

The experiment preserves separate source revisions for the trained checkpoint,
the active evaluator and follow-on initialization. No running checkout was
updated underneath a job.
