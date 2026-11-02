# Machine-readable experiment metrics

All paths are relative to `runs/<experiment-id>/`. JSON files are replaced atomically where live readers need a coherent snapshot. Epoch metrics append one JSON object per completed epoch, followed by flush+fsync. A process killed after a flush can leave a partial final line; readers should ignore an incomplete line until the next poll.

| File | Meaning |
|---|---|
| `experiment.json` | Orchestrator status `running`, `complete`, `failed`, `interrupted`; config, elapsed_seconds, phases with name/command/budget_seconds/status/returncode/elapsed_seconds, optional error/sync_error and model selection |
| `warm/config.json`, `final/config.json` | Exact training arguments, dataset locations, device, limits, initializer/resume, optimizer settings |
| `warm/manifest.json`, `final/manifest.json` | SHA256 dataset identities, sample counts and complete train/eval seed lists |
| `warm/metrics.jsonl`, `final/metrics.jsonl` | Completed epoch records (schema below) |
| `warm/heartbeat.json`, `final/heartbeat.json` | Latest completed checkpoint snapshot (schema below), refreshed at60s cadence and epochs; absence/staleness is not itself proof of failure |
| `initial.json`, `validation.json`, `correction.json` | Collection manifest: source teacher/rollout settings, seeds, sample count, collection_seconds, per-episode success/collision/bounds/altitude/distance/steps/simulation_time |
| `warm-development.json`, `final-development.json` | Closed-loop development scores for model selection, separate normal/blank/shuffle modes |
| `selection.json` | selected_checkpoint, warm_score, final_score, documented lexicographic selection rule |
| `evaluation.json` | Final held-out selected-model scores and per-episode outcomes; summary is grouped by normal/blank/shuffle |
| `warm/latest.pt`, `warm/best.pt`, `final/latest.pt`, `final/best.pt` | Trusted PyTorch checkpoints; dashboard must not deserialize them |

Epoch example (numbers illustrative):

```json
{"epoch": 12, "eval_mse": 0.008, "best_eval_mse": 0.007, "train_mse": 0.006, "epoch_seconds": 8.2, "samples_per_second": 1150.0, "cumulative_wall_seconds": 108.0, "device": "mps", "cpu_threads": 2}
```

Epoch is1-based after completion. MSE is averaged over examples and all four physical action components. It is an action-regression loss, not navigation score. Cumulative wall seconds includes previous resumed training time. Do not combine warm/final epoch counters without retaining stage names.

Heartbeat example:

```json
{"timestamp_utc": "2026-11-02T01:00:00+00:00", "run_name": "warm", "checkpoint": "latest.pt", "epoch": 12, "batch_offset": 128, "train_samples": 9000, "cumulative_wall_seconds": 110.0, "best_eval_mse": 0.007, "device": "mps"}
```

Heartbeat epoch is the number completed; batch_offset is the next sample offset within the deterministic current epoch. `best_eval_mse` is null before the first complete validation. Checkpoint file mtime plus heartbeat support liveness display; experiment phase status is authoritative for completion/failure. Checkpoint writes can wait on NAS; a stalled uploader must not affect training.

Evaluation `summary.normal` (also blank/shuffle) contains mean `success`, `collision`, `out_of_bounds`, `distance`, `altitude_violation_steps`, `simulation_time`. Rates lie in0–1; show a percentage only with `episodes_per_mode`. `episodes` contains individual scene seeds and boolean outcomes. Success is within0.22m of the waypoint; collision, leaving the arena, or leaving fixed0.5–1.5m altitude terminates. Timeout may have all three outcome flags false. Blank/shuffle are ablations, not extra independent trials for a combined success denominator.

Uploader contract: tail epoch JSONL, read atomic snapshots, post authenticated HTTPS from its own worker, retry/backoff/drop updates there. Do not import uploader code into the training loop or make training wait for HTTP. No endpoint/credential belongs in these files.
