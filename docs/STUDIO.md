# Mac Studio operation

For the current 150-epoch simulator experiment, follow the [unified launcher and preflight instructions](SIMULATOR_GPS_RUN.md#unified-150-epoch-simulator-run).

## Original baseline operation

Run these commands in the Studio checkout (normally `~/ai/drone-model`). The scripts also work from another working directory when invoked with their full path. They preserve the existing `drone-model` tmux session and use separate `drone-training` and `drone-dashboard` sessions.

```bash
bash scripts/setup.sh
bash scripts/studio-start.sh check
bash scripts/studio-start.sh preflight
bash scripts/studio-start.sh status
```

Setup reuses a valid Python 3.10 repository-local `.venv`. For a fresh environment it uses `python3.10` (`DRONE_PYTHON` overrides that executable); another Python minor version is rejected before installation. Missing pip is restored with the standard-library `ensurepip`. Install Python and tmux separately if missing. The check requires real MPS support and an existing writable NAS directory under a mounted filesystem, default `/Volumes/ML_Checkpoints/drone-model`. Set `DRONE_NAS_ROOT` to the actual existing NAS directory if different. The scripts never create or mount this directory. A writable check is preliminary; a completed preflight and inspection of NAS checkpoints provide actual save/sync evidence. Do not enable `PYTORCH_ENABLE_MPS_FALLBACK=1`.

Inspect the preflight's `experiment.json` and warm/final logs and verify its NAS checkpoint copies before starting the main experiment:

```bash
bash scripts/studio-start.sh train my-new-baseline-run
tmux attach -t drone-training
```

The main run uses the baseline 64 initial / 16 validation / 64 correction episodes, 60 warm / 160 final epochs, 10 development / 20 held-out evaluation episodes, explicit `--device mps`, experimental batch size 512, and a shared 14,400-second soft budget. `DRONE_MAX_SECONDS=3600 bash scripts/studio-start.sh train my-run` changes that budget. `DRONE_BATCH_SIZE=1024 bash scripts/studio-start.sh train my-large-batch-run` selects another batch size for both warm and final learning stages. Larger batches are experimental: measure actual MPS throughput and memory, then verify development and held-out quality; larger does not guarantee faster learning or better results. The preflight retains batch size 64 and fixed small episode/epoch counts and a 180-second budget. Shutdown, checkpoint serialization and NAS copying can extend the soft budget. Existing run directories are refused.

The launcher defaults to the original `wall` world. For the outdoor candidates, use `DRONE_ENVIRONMENT=grove`, `yard`, `slalom`, or `mixed` (deterministic mix of the three), for example:

```bash
DRONE_ENVIRONMENT=mixed bash scripts/studio-start.sh train outdoor-mixed-001
```

Outdoor launch defaults are 12 initial / 6 validation / 12 correction episodes and 1200 steps per episode. Reducing the episode counts keeps projected raw recorded RGB below the orchestrator's 8 GiB cap; the wall defaults remain 64/16/64 episodes and 400 steps. `DRONE_MAX_STEPS` overrides the step cap for all collection and evaluation phases; oversized combinations are rejected by the experiment. Environment, step limits and batch size are saved in `experiment.json`. Preflight retains 4/2/4 episodes and batch size 64, using the selected environment and step cap. Outdoor teaching quality and candidate batch 512 require actual development and held-out validation before interpreting them as improvements.

Detach from tmux with `Ctrl-b d`; the process keeps running. Press `Ctrl-c` inside the training pane to request graceful termination and checkpoint saving. Completed/failed panes remain visible. To launch another run after reviewing it, remove only that finished session with `tmux kill-session -t drone-training`, then choose a new run id. The outer experiment does not resume a whole run automatically. Stage-level `--resume latest.pt` requires unchanged datasets and training configuration; see [FIRST_EXPERIMENT.md](../FIRST_EXPERIMENT.md).

## Private dashboard

Connect the Studio to Tailscale, then run:

```bash
bash scripts/studio-start.sh dashboard
```

The launcher reads `tailscale ip -4` and binds the dashboard to that exact address on port 8765. Open the printed `http://100.x.y.z:8765/` URL from another device on the same tailnet, subject to your tailnet ACLs and the Studio firewall. No Tailscale Serve/Funnel configuration is changed. The dashboard has no login of its own; network access is its boundary. The launcher accepts only loopback or a Tailscale IPv4 host, and never binds all interfaces. If the Studio's Tailscale address changes, restart the dashboard.

For Studio-only access:

```bash
DRONE_DASHBOARD_HOST=127.0.0.1 bash scripts/studio-start.sh dashboard
```

Use `DRONE_DASHBOARD_PORT` to choose another port. An existing dashboard session is preserved; inspect its actual command and `.runtime/dashboard.log` before assuming a changed setting took effect. Stop only its session with `tmux kill-session -t drone-dashboard`, then relaunch to apply settings. Training continues independently. A launched session is not a readiness check: confirm the page loads and inspect the log if it does not.

The browser dashboard reads local experiment artifacts under `runs/`; it is not the simulator. PyBullet physics and image rendering run on the CPU; neural network learning and inference use MPS. Training can therefore have CPU-heavy collection phases with little GPU activity. The dashboard is a separate lightweight process and does not upload checkpoints or require the hosted Sites service.

## Status and logs

`bash scripts/studio-start.sh status` lists tmux sessions and the five most recently updated experiment records, including the last phase. Training output is in its tmux pane and detailed per-phase logs in `runs/<run-id>/`; checkpoint metrics are in `warm/metrics.jsonl` and `final/metrics.jsonl`. Dashboard output is in `.runtime/dashboard.log`. Local datasets remain on the Studio: automatic NAS mirroring covers checkpoints, JSON, JSONL and logs, not the recorded NPZ files.
