# Map96 balanced full-flight training

The user authorized a new approximately 50-epoch Studio MPS run after the map96
dataset completed. This replaces the previous preparation-only stopping point.
This is a measured training recipe, not a claim that the learning rates are
globally optimal or that navigation success has already improved.

## Data and model

- New map96 contract; preserve all map32 checkpoints and results.
- 72,578 training frames from 96 flights and 32 independent layouts; 18,091
  validation frames from 24 flights and eight separate layouts.
- Each causal sample includes RGB224, estimated local state, the observed
  three-channel 96x96 remembered map, and expert velocity/yaw labels. The map
  covers 24 metres; the forward sensor still observes only eight metres. Unknown
  surroundings are not supplied from privileged simulator geometry.
- LeViT-256 image backbone, spatial map encoder, GRU512 and velocity head. All
  weights train; pretrained batch-normalization running statistics stay fixed.
- Initialize the image backbone from the recorded original pretrained artifact;
  the new map/memory/navigation structure starts fresh under its new contract.

## Recipe

Batch two independent full flights, processed chronologically in 128-frame
chunks (6.4 seconds at 20 Hz). Hidden state persists across chunks and gradients
are detached between them. Padding never contributes to the loss. Full train
and validation caches stay in CPU RAM as uint8 images/maps; only a current GPU
chunk is expanded. Sequence order within each flight is preserved.

AdamW uses peak learning rates 0.00003 for vision and 0.0003 for the other
layers, weight decay 0.0001, gradient clipping at 1, two warmup epochs, then
cosine decay to one tenth by epoch 50. Float32 and strict MPS are required.

Training loss assigns equal aggregate weight to ordinary and critical examples.
Critical means significant lateral/yaw control, low forward command, or the
window around a recovery disturbance. Frequency is computed from training only;
labels determine loss weights and never become student inputs. The unweighted
train/validation errors remain visible separately for honest comparisons.

## Throughput evidence

Synchronized short forward/backward probes on actual flights measured:

| Flight batch / chunk | Frames per second | Result |
| --- | ---: | --- |
| 1 / 128 | 398 | finite, zero new swapouts |
| 2 / 128 | 559 | finite, zero new swapouts; selected |
| 3 / 128 | — | exceeded the 35% MPS allocation cap |

Batch two was about 40% faster and used approximately 13.75 GiB of driver memory.
These short probes do not establish sustained utilization or total-run speed;
the real epoch measurements are authoritative. GPU utilization briefly reached
100%; CPU simulation/evaluation and checkpoint I/O naturally lower it.

## Bounds, integrity and evidence

Run at most 50 epochs and eight cumulative hours, also enforced by an independent
process-group watchdog. Stop on new swapouts, nonfinite metrics, data/source
identity drift, failed NAS mirroring or invalid/incomplete evaluation. A real
file-based next-update resume proof runs before learning, checks model/optimizer
and RNG restoration, and verifies that all six model components update.

Keep one exact resumable checkpoint per epoch locally and hash-verify its NAS
copy. Keep latest, lowest validation error and highest flight score identities
separate. NAS also retains initialization/data/source identity and preflight
evidence. Existing datasets and checkpoints are never overwritten.

Every five epochs, evaluate 24 registered autonomous DEVELOPMENT flights: eight
new layouts, each with baseline, lateral disturbance and heading disturbance.
The Navigation and Recovery Index uses success=100, boundary exit=10, timeout=5,
collision=0; 70% navigation plus 30% balanced recovery, with families equally
weighted. Report all outcome counts as well. This new suite is separate from
the old 16-flight curves and is not an untouched final test. The final seed
range remains unconsumed. Evaluation changes neither weights nor training RNG.

The private dashboard reports this run only: stage/epoch, unweighted and critical
errors, completed development-flight scores and checkpoint identities. Scores
exist only at evaluated epochs; do not invent intermediate values.

Inspect the actual Studio processes and private runtime handoff before any
continuation. Do not restart a healthy run or alter its pinned source checkout.
