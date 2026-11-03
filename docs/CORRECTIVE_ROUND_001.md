# Corrective navigation round 001

This is simulator-only imitation learning. The student receives a 224×224 RGB
frame and 13 telemetry/goal values, and predicts three relative world-frame
waypoints. The simulator's tracker follows them; the student never receives
obstacle coordinates or the expert's map.

## Selected parent and collection

- Parent: `studio-diverse20-001/best.pt`, epoch 98.
- SHA-256: `4c00761799d5dd8f5bad4cea8f8906fadb604232a90e2ddd490b63aa77f6aefd`.
- Original evaluation: 43 successes, 11 collisions, and 6 boundary exits in 60 flights.
- New training plan: 400 flights, including all 17 failed evaluation scenes and
  383 new scenes weighted toward weak obstacle families.
- New validation plan: 80 independent expert flights across all 20 families.
- Fresh test reservations: 120 base-layout and 80 perturbed-layout seeds. The
  17 reused old test scenes are permanently retired from unbiased testing.

Run `scripts/prepare-corrective-round.py` once on the Studio to create the
immutable plans under `.runtime/corrective-round-001`. This script refuses to
overwrite an existing round.

Each training frame is captured at the student's actual current position and
paired with the expert's recommended waypoints at that same instant, before
the next action. All failure episodes and their observations remain on disk.
`expert_valid.npy` masks unsafe or unavailable expert targets during learning;
`expert_status.npy` records why. Mixed expert/student control in some fresh
flights supplies recoverable states as well as pure-student mistakes.

Use `--correction-device mps --control-noise 0 --workers 4`. Tiny CPU/MPS
prediction differences changed closed-loop outcomes in a diagnostic replay,
so CPU collection is not interchangeable with the parent's MPS evaluation.
The first 17 flights are staged with `--max-new-episodes 17`, checked by
`scripts/verify-retired-rollouts.py`, then continued with `--resume` and no cap.
Do not change the collection source revision while resuming this dataset.

Collection completed on the Studio with all 17 retired failures reproducing
their saved MPS outcomes. The 400 training flights contain 133,481 images:
120,327 have valid expert targets and 13,154 remain archived but masked from
learning. Outcomes were 282 successes, 78 collisions, 33 boundary exits, and
7 timeouts; these are collection outcomes, not a new held-out model score.
All 80 expert validation flights succeeded and supplied 28,759 valid images.
The new total is 162,240 images, or 381,624 including the original dataset.

The prepared archive version is
`64e844be63712ad7b141936a13aa131538c17d942d6e6b7fe89c5105e4f51c81`,
with 4,927,263,693 payload bytes. Publication verification is recorded separately
in `.runtime/corrective-round-001/backup-result.json` on the Studio.

## Storage and fine-tuning

Keep original and new datasets separately versioned on the NAS and in the
existing private Hugging Face bucket. The new version's multi-source catalog
references the immutable original version, avoiding duplicate uploads.
Use `scripts/backup-dataset-hf.py` with 400/80 counts and `dataset-lineage.json`;
verify publication and a restored archive before the main training run.

The follow-on learner starts from the selected parent weights with a fresh
optimizer. It samples original/corrective data equally, trains the output head
and last three MobileNet feature blocks, and freezes earlier blocks and batch
normalization running statistics. Settings: FP32, batch 512 subject to memory
checks, compressed RAM cache (20 GiB ceiling with 8 GiB system and 16 GiB model
headroom), 100 epochs, no head-only warmup, learning rates
1e-4 for the head and 3e-5 for the backbone, and an eight-hour cumulative cap.

Run the bounded MPS smoke first. The main trainer checkpoints locally at epoch
end (`--checkpoint-seconds 0`) and mirrors latest/best asynchronously to the
mounted NAS. A pending NAS copy is reported explicitly and cannot block GPU
training indefinitely. Old and new validation losses are reported separately.
Training loss is not a flight-success metric; compare the resulting checkpoint
with the parent on the reserved fresh simulated flights before judging progress.

The first full-cache attempt (`studio-corrective-001`, batch 768) stopped after
two updates when the compressor-growth guard fired. No new swap was observed,
and its recovery checkpoint was verified on the NAS. Preserve that attempt;
`studio-corrective-002` restarts from the selected epoch-98 parent at batch 512.

Batch 512 also tripped the original 1 GiB compressor-growth guard after seven
updates, without new swap. Preserve both stopped attempts. A fresh
`studio-corrective-003` calibrates an explicit 12 GiB compressor-growth allowance
with batch 512, a one-epoch stop, and a 900-second training-time bound. This is
an experimental ceiling: swap-growth rejection, the 8 GiB physical reserve,
and memory-pressure checks remain unchanged. Record initial updates and a full
training/validation pass, and require a stable plateau before continuing.

For the approved continuation, retain `--epochs 100` and
`--max-compressor-growth-gib 12`, omit `--stop-after-epochs`, and resume the same
checkpoint with `--max-seconds 28800`. Training time remains cumulative, and
the original preloading memory baseline is restored before rebuilding the cache.
Do not reset that baseline or raise the compression ceiling automatically.
