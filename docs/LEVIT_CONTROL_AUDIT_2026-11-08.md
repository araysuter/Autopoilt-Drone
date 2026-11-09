# LeViT direct attitude control audit, November 8, 2026

Read-only audit of simulator source and immutable base episode arrays. No training, checkpoint modification, simulator run or GPU workload was started by this audit.

## Source identity

Studio sweep checkout `/Users/generator/ai/drone-levit-sweep-001` reports commit `92b81a135379c7cce279c285ba6c500e1c3557cd`. Local and remote SHA256 match for `attitude_sim.py`, `levit_control_model.py`, `levit_sweep_training.py` and `levit_sweep_evaluate.py`. The dataset is the separate `levit-attitude-001` namespace, whose recorded source pin is `b87092905b8965c7092b4cc84fcea911d3a037d3`.

## Measured base dataset support

Read numeric arrays only from every episode listed in both manifests. No RGB decoding or checkpoint inference was needed.

| Metric | Train | Validation |
| --- | ---: | ---: |
| Episodes / frames | 120 / 88,374 | 30 / 22,282 |
| Altitude minimum / maximum, m | 0.900 / 1.100 | 0.900 / 1.100 |
| Altitude 1st / 99th percentile, m | 0.97995 / 1.01402 | 0.99422 / 1.01716 |
| Frames outside 0.95–1.05 m | 0.820% | 0.732% |
| Vertical velocity min / max, m/s | -0.10948 / 0.10878 | -0.10945 / 0.10879 |
| Collective min / max, fraction of max total thrust | 0.42595 / 0.47090 | 0.42595 / 0.47090 |
| Motor saturation fraction | 0 | 0 |
| Copy-previous-action normalized MSE | 0.00073628 | 0.00079198 |

Validation copy-previous-action RMSE by roll, pitch, yaw rate, collective is `[0.0155962, 0.0139896, 0.0522260, 0.00117095]` in normalized units. Physical collective RMSE is half the normalized value: 0.00058547 of maximum collective.

Both supervised training and validation consume the stored previous expert command; deployed simulation consumes the model's own preceding command. This creates an easy low-loss copy-last baseline and a covariate shift. The measurements establish that risk, not that the trained model actually copies its inputs. Compare actual validation MSE and perturbation sensitivities against this baseline before interpreting low losses as control quality.

Base data contain successful expert navigation, but almost exclusively level, near-hover flight. The documented QA file reports 120/120 training and 30/30 validation expert successes. Recovery behavior is not demonstrated by those successes. For example, at the registered low-altitude disturbance `z=.65, vz=-.15`, the expert's vertical acceleration formula requests 2.2 m/s² and approximately 0.544 collective before additional horizontal tilt compensation, beyond the base dataset maximum of 0.471. The action interface itself allows 0–1 collective.

## Source checks

- `attitude_contract.py:5-7,11-22`: 20 Hz control, 240 Hz physics; normalized actions map to roll/pitch ±0.35 rad, yaw rate ±1 rad/s, collective 0–1. No evidence that action range prevents recovery.
- `attitude_sim.py:83-96`: each action runs up to 12 physics ticks; observation gets a newly rendered frame and the actual applied preceding action. No old 80 Hz waypoint tracker runs here.
- `planner_sim.py:166-172` and `attitude_collection.py:65-79`: goal-relative world position, world velocity, Euler orientation, world angular velocity and altitude align with image timestamps. Current observation is paired with the action applied to its subsequent transition.
- `levit_control_model.py:74-81`: current image, telemetry and previous command enter a GRU512; all four commands are learned.
- `levit_sweep_training.py:141-162`: memory starts at a segment/episode boundary, carries through successive chunks and detaches every 128 frames (6.4 s). It is not reset every frame or ordinary chunk.
- `levit_sweep_evaluate.py:196-207`: a fresh hidden state is created for each flight and carried across steps.
- `attitude_sim.py:119-141`: the privileged expert computes geometric route labels plus outer-loop velocity/altitude control; it is not a learned policy. Its altitude controller is `clip(5*(1-z)-3*vz,-3,3)`.
- `recovery_teacher.py:118-134` and `attitude_sim.py:121-123`: a pose inside expanded obstacle clearance is rejected as `unsafe_origin`, and the expert raises. Safe geometric routes are not a dynamic recovery guarantee. Recovery preflight must handle/report this before its results can qualify a recovery suite.
- `levit_recovery_collection.py:38-49`: checkpoint seed traversal calls `key.lower()` on arbitrary dictionary keys, including integer optimizer keys. This is an actual collector bug, distinct from learned control failure.

No obvious sign, unit, frame alignment, action clipping or recurrent reset bug was found in these checks. This is source inspection, not proof of stabilizer correctness under every condition.

## Smallest next diagnostic sequence

1. Repair the checkpoint seed traversal and make expert preflight report invalid-route episodes as explicit failed/incomplete cases while preserving their traces. Confirm the teacher's feasible navigation and perturbation envelope before collecting recovery labels.
2. With fixed checkpoint, seeds and environment, compare unchanged policy against an explicitly labeled diagnostic variant that replaces only collective with a measured-state altitude controller. Use current tilt compensation and log requested/applied collective, z, vz and saturation. This intervention tests whether altitude errors are sufficient to explain the failures; it does not qualify the unchanged policy.
3. On stored validation sequences compare current model with previous-command copying; measure action sensitivity when previous action is replaced by hover, zeroed or perturbed and when RGB is ablated. These are off-distribution diagnostics, not equivalent training/evaluation runs. Follow with paired closed-loop tests only if they answer a specific remaining question.
4. Inspect short first-divergence traces against expert roll/pitch/yaw/thrust on the same pose. Separate altitude drift, lateral path error, heading lag and collision clearance. This identifies what recovery states and labels are missing before another training run.

If the checks confirm covariate shift, the next training change should address coverage and causal inputs under a fresh run identity, with bounded expert-validated recovery demonstrations. More capacity alone does not address the measured narrow altitude/action support or teacher forcing gap.

## Additional authorized CPU diagnostics

Single-thread float64 ridge regression (standardized inputs, bias, regularization 0.001) fit all training labels and scored all validation labels. No images, torch models or GPU were loaded. Normal equations and predictions were verified using direct NumPy einsum reductions with finite assertions.

| Numeric baseline | Validation normalized MSE | Collective normalized RMSE |
| --- | ---: | ---: |
| Copy previous expert command | 0.000791979 | 0.001170946 |
| Linear state13 only | 0.000769720 | 0.000549007 |
| Linear state13 + previous4 | 0.000749318 | 0.000510608 |
| Linear altitude + vertical velocity only | 0.007759651 across all actions | 0.000730225 |

These baselines show that base-data collective prediction is largely solvable from existing telemetry. They are offline fits within the narrow measured state distribution, not closed-loop policies or proof of recovery generalization.

Regenerated/hash-counted full scene dataclasses: 120 unique training geometries, 30 unique validation geometries and zero exact overlap. There are only six training geometries per family; tens of thousands of temporally correlated frames do not create that many independent courses. These geometry hashes were produced from the current matching sweep source, not independently recovered from rendered frames.

## Earlier waypoint-policy evidence constraining recommendations

A trajectory output alone is not a demonstrated cure. Earlier simulator experiments already used learned waypoints, mathematical tracking, longer memory, canonical current-pose teachers and current-policy DAgger:

- `MEMORY_ROUND_001_RESULTS.md`: original 30/40 versus untouched memory correction 23/40. Small attenuated correction gains did not persist robustly across later comparisons.
- `RECOVERY_ROUND_002.md`: moving loops, unsafe waypoint segments and waypoint/tracker skip-rule interactions were reproduced. A first target shorter than the tracker's 8 cm acceptance radius could cause selection of an unsafe/away-facing second target. Action-matched retention epoch 1 scored 15/40 and epoch 3 scored 23/40 versus parent 34/40. A horizon-consistent trajectory design would have to address these concrete weaknesses.
- `ACTIVE_TRAINING_CAMPAIGN.md:704-707`: paired original-versus-shifted colors on identical geometry yielded 9/12 versus 3/12 original-parent successes. This supports a perception/appearance weakness on those cases.
- `ACTIVE_TRAINING_CAMPAIGN.md:143,178-182`: later current-policy DAgger scored 9/48 at epoch 1 versus original parent 11/48; a later capped comparison on 40 common courses scored epoch 2=11, epoch 6=8, epoch 1=7. Collection from current-policy states had already been tried and did not by itself establish a solution.
- `.runtime/material-pilot-prep/epoch006-posthoc-teacher-001/findings.json`: canonical teacher disagreements at recorded student states included short predictions and opposite directions; 139 rows were unsafe origins and masked. Same-state parent shadow predictions also disagreed in some cases. This does not isolate recurrent memory as the cause.

The direct-attitude teacher uses full geometric shortest paths, whereas the student sees a 90° body-forward image plus history. Global routes can depend on geometry outside current/past visibility. This is a plausible observability ambiguity, not an established contradiction in actual collected labels. More varied teacher data should be evaluated for observable local decisions and dynamic safety rather than assumed to solve it.
