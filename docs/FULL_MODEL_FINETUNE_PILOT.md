# Full-model fine-tuning pilot

Status: the three-update Studio MPS viability probe passed. Full-trainer
checkpoint/resume acceptance and a learning-quality pilot remain pending.

## Measured viability

On 2026-11-04, isolated source `cdcebe296ae80209cb7780d29933885d86e72cd0`
ran one genuine 128-frame training window through three FP32 MPS optimizer
updates. All 6,335,810 parameters were trainable; early/late vision, BatchNorm
affine weights, waypoint head, projection, GRU and residual groups had finite,
nonzero gradients and changed weights. Three individual squeeze/excitation
tensors had zero gradients on this sample; this is not proof that every tensor
receives a nonzero gradient on every sample. BatchNorm running buffers stayed
unchanged. Before training, predictions exactly matched the selected epoch2
checkpoint on this window.

Warm steps took 0.707 and 0.704 seconds per window (128 images); the first
step took 3.923 seconds. Sampled maximum MPS driver allocation was 8.27 GB,
and no new swap was observed. Total guarded process time was 10.76 seconds.
This is a one-window benchmark, not whole-dataset throughput or flight quality.
At this measured batch1 rate, 246,325 full windows would take roughly 48 hours
of step time alone, so old cached-feature epoch timings do not carry over.

Proof SHA256:
`193d4579986d3350d7022d0a32d8f9ed003fb7eeaeda37e68c8e4f8c908d2717`.
Runtime evidence is kept outside Git in `.runtime/full-finetune-prep/completed/`.
The probe artifact was hash-verified on mounted NAS; it is explicitly
evaluation-only, not a resumable trainer checkpoint. No navigation improvement
or full-trainer NAS resume has been demonstrated by this probe.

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
