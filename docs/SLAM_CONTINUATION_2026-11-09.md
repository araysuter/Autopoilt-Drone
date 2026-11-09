# Map-enabled local-map continuation: epochs 26–75

The user authorized 50 additional epochs after reviewing the 25-epoch pilot.
The subsequent user instruction selects only the map-enabled arm; the
map-disabled baseline ends at25. Continue with unchanged data, architecture, map semantics,
learning rates, loss and flight ordering. Preserve the completed pilot and all
its checkpoints. No fresh confirmation layouts enter training or evaluation.

## Pilot evidence

Both arms completed 25 epochs. Every epoch receipt reports zero new swapouts.
Both epoch-25 files match the recorded SHA256 and mounted NAS copies.

| Epoch-25 model | Navigation goals /8 | Nav collisions / exits | Recovery goals /8 | Recovery collisions / exits | Index |
| --- | ---: | --- | ---: | --- | ---: |
| Map enabled | 1 | 4 /3 | 0 | 4 /4 | 12.875 |
| Map disabled | 0 | 3 /5 | 0 | 6 /2 | 5.125 |
| Map-enabled weights, map hidden at evaluation | 0 | 6 /2 | 0 | 5 /3 | 2.875 |

No timeouts or invalid trials occurred. The map-enabled policy first reached one
navigation goal at epoch25; this is limited development evidence, not strong
navigation or a real SLAM/GPS-denied flight result. Its validation command MSE
fell from0.02626 to0.01005; zero-map validation fell from0.02643 to0.01199.
Median epoch duration was about64seconds. More training is an explicitly requested
experiment; lower imitation error does not guarantee more successful flights.

## Exact continuation and bounded operation

The original trainer's25-epoch limit remains the default. Explicit
`--extension-parent` and its SHA enable the separate trainer identity
`slam-raw-rgb-map-paired-tbptt128-extension75-v2`. Only the registered original
source's trained epoch25 is eligible. A migration allows changes only to trainer
version/hash and enclosing source commit; model, data/sensor hashes, helper code,
initialization fingerprint, seed and optimizer settings must match exactly.
Weights, AdamW moments/steps, all RNG states and cumulative training time carry
forward. Each subsequent five-epoch block resumes this exact extended identity.
This is not a fresh optimizer or a model-only warm start.

The new output root contains epochs26–75; the old root keeps epochs1–25. Reuse the
original dataset directly on Studio. The completed map-zero baseline remains
available, but is not an equal-duration control beyond25. Run StudioMPS with
no fallback, five epochs then the unchanged16-flight development suite.
Preserve once-per-epoch verified NAS versions,
finite-update and file-resume checks, and the no-new-swap stop. Stop at75 total
epochs, training/data errors, the original10800-second cumulative per-arm bound,
or the new four-hour campaign watchdog. No automatic additional training follows.

The private dashboard combines the verified pilot history with extension results,
labels progress out of75, and retains separate map-enabled/map-disabled curves.
The map-disabled curve ends at25; skip the additional map-hidden ablation for
this map-only continuation. Review completed goals/collisions and
recovery before another curriculum or architecture decision. No HF upload/rewrite
is required for this unchanged-dataset continuation.

## Live handoff

The original paired scheduling worker is suspended while its active map-enabled
26–30learner finishes uninterrupted. A separately pinned `slam-map-only.py`
verifies that block and its NAS copies, retires only the suspended old scheduler,
then evaluates30 and queues35–75 for the visible arm alone. Training and evaluation
still execute from immutable source40466e32895cc67ee0c3a804a7209ad553be5127;
the new scheduler has a separate recorded commit. The original deadline remains.
This reduces total work by omitting the second arm, not by making an epoch faster.
