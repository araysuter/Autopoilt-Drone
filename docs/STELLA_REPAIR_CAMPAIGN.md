# Four-arm simulator recovery campaign

This experiment measures whether training on physically varied launches and expert recoveries improves full-route navigation. Each arm forks all learned weights of the same trained Stella policy and initializes a fresh optimizer. The original checkpoint and version 2 corpus remain independently reproducible.

| Arm | Original supervised controls | Jittered teacher launches | Expert recoveries |
| --- | ---: | ---: | ---: |
| Control | 100% | 0% | 0% |
| Jitter | 75% | 25% | 0% |
| Recovery | 75% | 0% | 25% |
| Combined | 50% | 25% | 25% |

The nominal percentages apply to sampled controls per epoch. The trainer uses integer quotas and records the counts actually used. Each branch has the same supervised-frame budget, update count, 50-epoch learning-rate schedule, RGB input and 96×96 Stella map input. An augmented flight may appear more than once per epoch. The coverage report records its distinct episodes and available expert frames.

## What counts as evidence

1. Run the selected parent on exact training starts and on physically perturbed starts with a fresh recurrent state and a live Stella engine. Compare autonomous outcomes with the teacher's completion on those training layouts. The registered two-layout monitor tracks specific failure cases throughout training.
2. Generate supplemental examples exclusively from training layouts. The jitter set records an expert-controlled flight from a perturbed physical launch. The recovery set requires a failed autonomous flight, valid learner history, expert actions from the intervention, and a completed physical goal hold. The trainer reconstructs recurrent history from the actual preceding observations and fits the expert-controlled suffix.
3. Each epoch measures supervised train and validation action errors. Every fifth epoch flies the autonomous development Full60 and the separate exact-start training monitor. Full60 retains its historical weighted index. Checkpoint selection first maximizes full-route successes, then minimizes full-route collisions and exits, then maximizes successes and minimizes unsafe outcomes across all three starts.
4. After all four arms finish, freeze the development-selected finalist. The finalist audit compares it to the original parent on the same 20 pre-registered layouts outside the reviewed catalog. Report newly completed and lost flights and collision/exit changes before deciding which weights to promote.

## Running and resuming

Use the project Studio environment with strict PyTorch MPS and the frozen source bundle. `python -m drone_nav.real_slam_train_probe --help` and `python -m drone_nav.real_slam_corrections --help` describe the train-layout probe and collection inputs. Pass the completed jitter and recovery manifest paths to `scripts/campaign/run-goalhold-training-campaign.py`.

Use the scheduler's `--smoke` mode with the requested arms and concurrency before starting a parallel wave. The profile measures overlapping optimizer steps and host swapouts on the same machine. Production uses the same arguments without `--smoke`. Reissuing the production command resumes from verified checkpoints. Include `--campaign-root` on the read-only Studio dashboard to display arm progress and closed-loop results. Run `python -m drone_nav.repair_finalist_audit --help` for the final paired comparison.
