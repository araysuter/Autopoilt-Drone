# Training metrics uploader

This stdlib companion runs in a separate process on the Mac Studio. It reads only config.json, metrics.jsonl, latest.pt file metadata and explicitly selected evaluation JSON. It never opens checkpoint contents or sends datasets, videos, absolute paths, credentials, or arbitrary config fields.

Site: https://drone-training-observatory.araysuter.chatgpt.site

Install only `upload_metrics.py`; no Python dependencies. Keep checkpoints/data on training storage. Use an isolated state directory per run and a single uploader process per state directory.

## Authentication

An owner-authorized executor can call Sites `get_site` for project `appgprj_6ae7ee84795c81918a2e214948ccee08` and use its `siwc_bypass_bearer_token`. Transfer the value only through process stdin to `--token-stdin`. Do not print it, write it to a file, place it in shell arguments, source, logs, or a client bundle. `DRONE_SITES_TOKEN` also supports a preexisting secure runtime environment. `.env.example` documents key names only. No credential is packaged here.

The caller sends `OAI-Sites-Authorization: Bearer <token>` only to the exact private Site origin. The uploader rejects redirects and requires HTTPS. Sites dispatch authenticates service access; this shared data endpoint is appropriate only while the Site remains owner-private. Do not change its audience without first adding narrower application authorization.

## Run

Start this separately from training, with the token supplied through an authorized stdin pipeline:

```text
python3 upload_metrics.py --token-stdin \
  --site https://drone-training-observatory.araysuter.chatgpt.site \
  --run-dir /actual/mac-studio/run-directory \
  --run-id YOUR_RUN_ID --label 'Mac Studio imitation run' --kind long \
  --status running --status-file /actual/private/runtime/status.json \
  --state-dir /actual/private/runtime/uploader-YOUR_RUN_ID \
  --evaluation /actual/mac-studio/evaluation.json
```

`--status-file` is optional. Its contents are `{"status":"running"}` initially; an authorized training supervisor atomically changes it to `completed`, `stopped`, or `failed` after the training process exits and its result is known. Epoch cap reached does not by itself mean completion: early stopping and time limits are possible. Without supervisor integration, pass the known status explicitly for a final `--once` upload after stopping the ongoing uploader. Do not leave a running uploader active after training exits.

`--started-at` accepts an explicit UTC ISO timestamp; absent timestamps stay unknown. `--role teacher` is reserved for teacher evaluation, distinct from learned student runs. `--kind smoke` clearly labels pipeline checks. A teacher-only directory may contain no metrics/config and use `--evaluation` to upload its report.

Uploads poll every 30 seconds, use a 15-second timeout, and back off to at most 300 seconds after errors. The local spool stores only safe metrics. A crash after server acknowledgement can retry a batch; run revision and `(run ID, epoch)` keys prevent duplicate points. Complete JSONL lines are consumed in batches of 100. If there is a backlog, repeated cycles drain it; `--once` processes one batch. Malformed source data is retained for operator inspection and never advances the cursor. The dashboard polls every 15 seconds and marks a running source stale after 180 seconds without source observations. An uploader heartbeat proves the uploader observed files, not that the training process is alive.

Do not reuse a run ID for a fresh experiment, or truncate a running metrics file. Resume appends epochs to the same run. Only one producer should own a run ID.

## Local validation

`--dry-run` prints the safe payload with no network call; it does not advance the cursor or write a spool. Existing pending state is reserved for retries; use a fresh state directory for dry-run validation. `python3 -m unittest discover -s uploader -p 'test_*.py'` verifies cursor, partial-line and credential redirect behavior.

## Integration boundary

The Site is hosted and separate from the Studio/NAS. Nothing here opens an inbound Studio port or remotely executes commands. Remote installation, status supervision and secure credential injection belong to the coordinating executor. Do not claim an active live feed until it has received a real Studio upload.

## Staged Studio experiment (current trainer)

Use `--experiment --run-dir /actual/runs/studio-imitation-001 --run-id studio-imitation-001 --kind long`. Do not point a flat uploader at the experiment root. This mode reads experiment.json, warm/final config + metrics + heartbeat and the development/final evaluation JSON automatically; omit --status-file and --evaluation. It publishes one experiment summary plus `studio-imitation-001-warm` and `studio-imitation-001-final` records with independent epoch cursors. No warm/final epoch collisions occur.

Statuses translate `complete` to `completed`, `interrupted` to `stopped`, and a phase `timed_out` to `stopped`. The experiment record uses overall status; each stage uses its own phase status. Stage freshness uses trainer heartbeat timestamp; summary freshness uses experiment.json modification time. Source staleness during a long collection phase does not prove process failure. Device comes from actual experiment/stage config. Final `evaluation.json` is held-out; stage development evaluations are explicitly marked development. Final held-out evaluation can refer to selected warm or final best weights, so it belongs to the experiment summary.

Stop any older flat uploader for the same experiment ID and use a new state directory when switching modes. Run ID must leave room for the `-warm` / `-final` suffix (maximum 80 characters total). An in-flight multi-record batch retries idempotently as a unit. No service credential file is supported: secure stdin or a preexisting secure environment only.
