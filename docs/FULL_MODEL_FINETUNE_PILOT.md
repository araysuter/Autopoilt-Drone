# Full-model fine-tuning pilot

Status: preparation only; no new training has launched.

The user requested testing an unfrozen current model before moving to EVA-02.
This supersedes the proposed larger-backbone experiment, not the paused schedule.
The current model has 6,335,810 parameters including memory, of which only
1,385,993 were trainable in the recent cached-feature recovery experiments.

## Isolated experimental arm

- Initialize a new student from validation-best epoch 2, checkpoint SHA256
  `6e76f635eb6d25ef843d29c62bbf72f2dc3d6d106a942dc4db9cbadb8ae3d4d7`.
- Make all student parameters trainable: MobileNet backbone, waypoint head,
  projection, GRU and residual head. Keep BatchNorm running statistics fixed;
  its learned affine weights still receive gradients.
- Preserve native 224-pixel RGB, state13, causal previous-action9, the
  128-observation window and its reset/padding semantics, three relative
  waypoints, simulator physics, and the existing tracker.
- Use a new model/checkpoint contract, new run, and fresh optimizer. Do not
  represent this as exact continuation of the frozen-backbone optimizer.
- Preserve all old checkpoints and the original control policy.

## Inputs and supervision

Student inputs must be raw RGB. Cached MobileNet features become stale when
the encoder changes and must not enter the student forward path.

The original unchanged 4c007 checkpoint remains a separate frozen teacher for
anchor and successful-flight-retention targets. Its verified cached features
may be used to compute those fixed targets only, with exact raw-row alignment.
Current DAgger targets and unsafe-label masks remain unchanged. Retain temporal
rows even where endpoint labels are masked; never compact history around them.
Keep existing train/validation/development/final splits and source provenance.

## Acceptance before a training commitment

1. CPU tests of unfreezing, differentiable image and parent-head paths,
   initialization parity, action timing, padding and raw-row/target binding.
2. Publish reviewed source through the GitHub plugin into an isolated Studio
   checkout. Leave the existing learner checkout and dashboard untouched.
3. At most 300 seconds of actual strict-MPS preflight, initially one full
   128-frame window per batch: forward/backward, finite gradients in vision,
   waypoint head and memory, actual updates, bounded memory/no new swap, and
   checkpoint/NAS restore evidence. Do not infer feasibility from forward only.
4. Use measured throughput to choose a small balanced pilot and disclose its
   actual sample/update count. The old cached-feature batch512 and four-minute
   epochs do not predict full-model training speed. Do not silently shorten
   context, truncate image gradients or call a subset a full dataset epoch.
5. Compare closed-loop simulator outcomes with immutable epoch2 and original
   controls before more training. Previously inspected scenes are development
   evidence; no sealed-final layouts enter training or model selection.

Proposed initial optimizer rates: vision 1e-5, other learned weights 1e-4,
subject to numerical/throughput preflight. The recurring automation stays paused.
