# Drone Training Observatory

Owner-private Sites dashboard with D1 persistence. Read-only UI; no training or remote machine controls.

The trainer's `metrics.jsonl` maps directly to epoch loss and throughput. Separate evaluation reports provide normal/blank/shuffle/teacher scores. Missing source values remain empty. A running observation older than three minutes displays stale. Freshness means the uploader observed files, not that a trainer process is alive. Teacher and student, smoke and long runs stay distinct.

## Source and deployment

Site ID lives in `.openai/hosting.json`. D1 binding `DB` is provisioned by Sites. Drizzle migrations are schema-only and are applied by the supported Sites publishing workflow. The deployed Site uses Sites' `cloudflare_artifact` provider; its source is also retained in this GitHub repository. All GitHub operations, if ever introduced, must use the GitHub plugin per the workspace instruction.

Build via the installed Sites plugin `scripts/build-site.mjs`. Checks: `node_modules/.bin/tsc --noEmit` and `python3 -m unittest discover -s uploader -p 'test_*.py'`. Local D1 migrations use the starter commands with `dist/server/wrangler.json` and `.wrangler/state`; local preview is separate from production. Mac preview can use `CHOKIDAR_USEPOLLING=true WRANGLER_SEND_METRICS=false XDG_CONFIG_HOME=/private/tmp/drone-dashboard-config npm start -- --port 4317` when native file watches are exhausted.

## Data API

`GET /api/runs` lists the latest 100 run records and up to 2000 latest epoch points for the selected/latest run. `?run=RUN_ID` selects one. `POST /api/ingest` accepts strict, bounded JSON (`lib/validation.ts`), updates run metadata by monotonic revision, and upserts epochs idempotently. Payload cap: 128 KiB, 100 epoch points, four evaluation modes. No CORS; cross-origin browser writes are rejected. The private Sites dispatch provides authenticated browser and service access. Do not make this Site public without introducing narrower application authorization first.

Only safe allowlisted metadata reaches D1. Checkpoints, datasets and videos remain on training storage. See [uploader/README.md](uploader/README.md) for installation and secure process-stdin authentication. No token belongs in source or a file. Remote uploader placement/status supervision remain the coordinating executor's responsibility.
