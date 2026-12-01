# Recurrent PPO simulator runs

Run `ppo_v3.py` from the simulator workspace with `drone_nav` and the experiment directory on `PYTHONPATH`. Supply a trained 19-value, RGB224, dense Stella map96 policy under the checkpoint's `model` key. Each stream owns its flight, native mapper and history. A single learner collects the full rollout under frozen weights before updating. The camera encoder and projection stay frozen across all updates. The recurrent controller, telemetry and map encoders, action head, exploration scale and value head learn from the rollouts.

## Start a short comparison

Run from the repository root with the project simulator environment active. Set `INITIALIZER`, `TRAIN_ROUTES`, `BRIDGE` and `VOCABULARY` to local paths. This smoke test runs three updates at four streams of 128 steps each, with three PPO passes. Each update uses 512 new transitions. The stream count and minibatch parameters can be benchmarked independently.

```sh
PYTHONPATH=.:experiments/reward100k python experiments/reward100k/ppo_v3.py \
  --device mps --checkpoint "$INITIALIZER" --output runs/ppo-v3-smoke \
  --routes "$TRAIN_ROUTES" --bridge "$BRIDGE" --vocabulary "$VOCABULARY" --starts mixed \
  --streams 4 --cycles 3 --rollout 128 --passes 3 --seed 415 \
  --exit-cost 10 --collision-cost 10
```

The example uses Studio MPS. Specify `--device cuda` on the Ubuntu benchmark host. `--bridge-helper` records the hash of a separately installed executable when the launcher is a wrapper. A configured `STELLA_RUNTIME_IMAGE` is recorded in the receipt. The default process start method is spawn on macOS and forkserver on Linux.

- Start the production budget manually. Use `--steps 100000` in place of `--cycles 3` for exactly 100,000 fresh transitions across all streams. A rollout can end partway through the final batch. Earlier partial flights continue across normal update boundaries.
- `--starts full` uses baseline training routes. `mixed` assigns persistent per-stream roles so full launches keep roughly two thirds of transition exposure. Suffix starts move earlier after six successes in eight attempts on each suffix stream. Recovery streams use training recovery routes. `--starts fixed` honors a supplied diagnostic catalog and cycles through it per stream. Fixed diagnostic catalogs and development flights have separate uses.
- Supply the historical training export to compare original starts. Select the launch-setback export for revised full starts. Suffix starts reconstruct the original reviewed route. Record which export each checkpoint used.
- `--action-prior lidar --residual-scale 0.1` selects a **different simulated sensor and action contract**. An ideal planar range scanner and deterministic local planner supply the base command. A new residual actor starts at zero deterministic correction. Its sampled, bounded output can adjust each normalized axis by at most 0.1 before final actuator clipping. PPO scores the sampled Gaussian latent. Evaluation must apply the same range prior, residual scale and final clipping.
- Each physical terminal cuts the advantage trace. An artificial episode timeout bootstraps from the last observation and recurrent state before reset. Ordinary rollout boundaries bootstrap from the continuing flight. The value loss updates the value head alone.

## Read results

`config.json` identifies the host, exact initializer, route export, simulator bridge, vocabulary, reward version, gamma, costs, sampling roles and training source hashes. `cycles.jsonl` records per-mode transition counts, terminal outcomes, reward components, value fit, policy divergence, clipping, action spread and training throughput. The logged throughput includes collection and learning and excludes saving. `fixed_rgb_substitution_after` swaps features across fixed RGB exposures with telemetry, map and memory held constant. Physical matched flights determine whether that sensitivity produces useful steering.

`final.json` identifies the saved final checkpoint and the exact number of fresh transitions. Earlier periodic checkpoints remain addressable by cycle, and `latest.pt` points to the most recently saved one. A new invocation with `--checkpoint` begins a fresh rollout experiment with a new output directory. Starting an experiment from weights resets the flight states, optimizer and update schedule. A critic is reused only when reward identity, costs, discount and policy contract match.

For paired penalty sweeps use `penalty_smoke.py` with its qualified training-only terminal catalog. Compare deterministic flight outcomes for the initializer and every resulting checkpoint, along with the actual count of each terminal experienced during learning. Report duration-limited probes separately from complete full-course tests. Keep historical and revised launch scoreboards distinct.
