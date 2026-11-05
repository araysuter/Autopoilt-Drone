# Audited temporal planner experiment

This simulator-only candidate keeps the best original planner frozen and adds
a causal memory head. It does not replace either existing checkpoint or claim
an improvement until closed-loop comparison is complete.

## Dataset audit and training view

The Studio audit preserves all 381,624 observations. The immutable masks allow
364,080 endpoint labels: original train 183,183, original validation 35,601,
corrective train 116,537, and corrective validation 28,759.

Excluded targets are 600 rows from one failed original expert flight, 13,154
explicitly invalid corrective targets, and 3,790 provisional recovery targets.
The latter depend on the expert's cached route, which is not an observed input.
This quarantine is a hypothesis to test, not proof those targets caused the
regression. Failed corrective episodes remain represented. Old arrays, manifests,
and checkpoints are unchanged. Invalid targets do not remove observations from
the context window or compress time.

All source hashes, shapes, dtypes, finite values, 10 Hz timestamps, target ranges,
and train/validation separation passed. No exact repeated state vectors appeared,
so no exact state/image conflict was found. Similar observations can still be
ambiguous. Legacy original data lacks recovery-status sidecars.

## Observation and model contract

New contract: `mobilenetv3large224-state13-context16-gru256-waypoints3-v1`.
The parent is `studio-diverse20-001/best.pt`, epoch 98, SHA256
`4c00761799d5dd8f5bad4cea8f8906fadb604232a90e2ddd490b63aa77f6aefd`.

Each prediction receives the most recent 16 images and state13 observations at
10 Hz, a maximum 1.5-second span. Early-flight windows use only their available
prefix; future padding is masked. No window crosses an episode boundary.
The original data did not record executed commands, so commands are not inputs.

The frozen parent encodes each image into 3,840 FP32 features. A projection and
256-unit GRUCell process the sequence; a zero-initialized residual adjusts the
parent's waypoint logits. There are 1,383,689 trainable temporal parameters and
6,333,506 total parameters. The output remains three relative world-frame
waypoints, followed by the unchanged 80 Hz simulator controller. At inference,
only the newest frame is encoded, and the memory head recomputes the bounded
window. It cannot remember information older than 16 observations.

Features are cached on the Studio with parent, encoder-tensor, encoder-source,
source-data, and audit hashes. Batch1/batch64/batch128 calibration checks both
features and parent predictions. Training loads the roughly 6 GB feature cache
into RAM, with explicit memory/swap guards, and trains only the memory head on MPS.
The proposed first experiment uses 75% original and 25% corrective samples,
balanced across episodes so long failed flights do not dominate a source.

## Acceptance and separation

Verify actual MPS forward/backward, unchanged frozen parameters, saved checkpoint
restoration, NAS hashes, and bounded training before a longer run. Report
validation loss separately from actual flight success, collision, and timeout.
The previous 200 test scenes are now development evidence. Development seeds
650000–650039 are used for candidate comparisons. The initial pilot consumed
700000–700039; the expanded ten-edit search reserves 700040–700079 for a separate
confirmation after selection. Later fresh tests must avoid all consumed seeds.

The direct-weight-edit experiment scales only the learned temporal residual's
final weights and bias in independent evaluation-only copies and compares them
with the untouched memory candidate and original parent. See
`WEIGHT_EDIT_EXPERIMENT.md`. No edit overwrites a parent, and no edited optimizer
state is resumed. A verified weights-only initializer supports a fresh training
run if a candidate earns that follow-up through closed-loop evaluation.
