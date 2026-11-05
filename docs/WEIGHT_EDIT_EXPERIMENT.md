# Direct temporal weight edits: bounded candidate comparison

This simulator-only experiment changes a copy of a trained temporal checkpoint
without an optimizer or gradients. The unchanged parent and temporal model stay
available as controls. It does not operate a real vehicle.

The hypothesis is narrow: if the memory residual overcorrects the frozen parent,
halving its final linear weights and bias reduces that correction in pre-tanh
waypoint coordinates. The frozen CNN, parent head, projection and GRU weights
remain bitwise identical. The causal 16-observation contract, action bounds,
normalization, hidden-state reset and 10 Hz observation rate stay the same.

The initial pilot tested `--residual-scale 0.5`. The user subsequently authorized
ten independent candidates: scales 0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8,
and 0.9, each derived directly from the same untouched trained checkpoint.
Scale zero is a parent-equivalent control. There is no random search or
recurrent-gate change; those would require a separate justified hypothesis.

## Run and audit

Use a trusted local checkpoint selected by memory training. The directory must
already exist; this command never creates storage or mount directories:

```sh
python scripts/edit-temporal-weights.py \
  --checkpoint /absolute/path/to/memory-run/best.pt \
  --output /absolute/path/to/memory-run/residual-half-eval.pt \
  --residual-scale 0.5
```

The script refuses an existing output, an already edited descendant, an
incompatible contract, nonfinite tensors, and a no-op/zero-initialized residual.
It writes a separate checkpoint and `.pt.edit.json` audit. The audit records the
input/output file hashes, deterministic model-tensor hashes, exact changed
keys and counts, per-key and total relative L2 deltas, unchanged-tensor check,
and source ancestry. Original evaluation metrics belong to
`source_checkpoint_metadata`, not the edited model. Config and data/encoder
provenance remain available. No source checkpoint is overwritten.

The new artifact has `checkpoint_type: evaluation-only-weight-edit` and
`resumable: false`, and carries no optimizer or RNG resume state. Trainers must
reject it for resume. Loading it for inference uses the existing temporal model
contract. This is an evaluation candidate, not a newly trained continuation.
After selection, `temporal_training --init-temporal-checkpoint` can load its
weights into a fresh run with a new optimizer, RNG and epoch counter. It verifies
the exact frozen parent, model/environment/cache metadata, and immutable source
hash. This is distinct from `--resume`, which still rejects evaluation-only
edits. Supply `--evaluation-ledger` to retain consumed development/test seeds;
both initializer and ledger are hashed and rechecked on subsequent resume.

## Selection and evaluation

Compare unchanged trained memory with its half-residual copy on identical
simulator development seeds 650000 through 650039. Keep scene families,
observation settings, reset behavior and evaluation budget fixed. Compare
success, collision, bounds/altitude, final distance and progress/stall outcomes;
retain per-episode records and exact checkpoint hashes. Training loss is not
closed-loop success evidence.

Select once using development results. Only then evaluate the chosen policy on
a fresh 700000-series final split. Do not use final outcomes to choose another
edit. Every reported result must identify its split, episode count and source
checkpoint. An unchanged-memory win or null result is a valid outcome; the
script's successful write does not establish improved navigation.

The initial half-residual pilot completed 16/20 development flights versus the
parent's 15/20, but only 29/40 fresh flights versus the parent's 35/40. Thus it
did not establish an improvement. Seeds 700000–700039 are now consumed and must
not be reused as fresh confirmation. The expanded search ranks candidates on
650000–650039 by success, then fewer collisions, then fewer timeouts; it reserves
700040–700079 for one separately frozen selection. The search is bounded to
four evaluator processes and one hour. No candidate is automatically promoted
or trained merely because it wins among edited alternatives.

## Relationship to the article

The motivating primary article is
[Sparks of Weight-Space Programming](https://rikiyat.github.io/blog/weight-space-programming/)
(Takehi, Teoh, Zhang and Khattab, November 2, 2026). Its successful examples
reason about a particular failure and edit weights without gradients. Its
Gemma experiment did not establish improved general reasoning. That limitation
matters here: residual attenuation tests a known architectural control, and does
not claim to identify a learned neuron circuit or reproduce the article's
mechanistic interventions. Any benefit must come from the simulator comparison.
