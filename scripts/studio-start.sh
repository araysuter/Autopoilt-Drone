#!/usr/bin/env bash
# Directory-independent Mac Studio launcher. No service installs or global Serve changes.
set -euo pipefail
ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
PYTHON="$ROOT/.venv/bin/python"
NAS_ROOT="${DRONE_NAS_ROOT:-/Volumes/ML_Checkpoints/drone-model}"
PORT="${DRONE_DASHBOARD_PORT:-8765}"
fail() { printf 'Error: %s\n' "$*" >&2; exit 1; }
need_python() { [[ -x "$PYTHON" ]] || fail 'Missing .venv; run bash scripts/setup.sh first.'; }
tailscale_bin() {
  if command -v tailscale >/dev/null 2>&1; then command -v tailscale
  elif [[ -x /Applications/Tailscale.app/Contents/MacOS/Tailscale ]]; then printf '%s\n' /Applications/Tailscale.app/Contents/MacOS/Tailscale
  else return 1; fi
}
dashboard_host() {
  if [[ -n "${DRONE_DASHBOARD_HOST:-}" ]]; then printf '%s\n' "$DRONE_DASHBOARD_HOST"; return; fi
  local ts
  ts="$(tailscale_bin)" || fail 'Tailscale CLI unavailable; set DRONE_DASHBOARD_HOST=127.0.0.1 for local access.'
  "$ts" ip -4 || fail 'Tailscale IPv4 unavailable; connect Tailscale first.'
}
check_dashboard() {
  need_python
  HOST="$(dashboard_host)"
  "$PYTHON" - "$HOST" "$PORT" <<'PY'
import ipaddress, sys
host = ipaddress.ip_address(sys.argv[1])
if host != ipaddress.ip_address('127.0.0.1') and host not in ipaddress.ip_network('100.64.0.0/10'):
    raise SystemExit('Dashboard host must be loopback or an exact Tailscale IPv4 address')
if not 1 <= int(sys.argv[2]) <= 65535:
    raise SystemExit('Dashboard port must be between 1 and 65535')
PY
}
check_training() {
  need_python
  "$PYTHON" - "$NAS_ROOT" <<'PY'
import os, sys
from pathlib import Path
import torch
from drone_nav.training import mounted_nas
if os.environ.get('PYTORCH_ENABLE_MPS_FALLBACK') == '1':
    raise SystemExit('Unset PYTORCH_ENABLE_MPS_FALLBACK: explicit MPS is required')
if not torch.backends.mps.is_available():
    raise SystemExit('MPS unavailable: run training on the Mac Studio')
nas = mounted_nas(Path(sys.argv[1]))
if not os.access(nas, os.W_OK):
    raise SystemExit(f'NAS root is not writable: {nas}')
print(f'MPS available; mounted NAS root: {nas}')
PY
}
start_session() {
  local session="$1" worker pane
  shift
  command -v tmux >/dev/null 2>&1 || fail 'tmux is required (install with brew install tmux).'
  if tmux has-session -t "=$session" 2>/dev/null; then
    printf 'Session already exists: %s\nAttach: tmux attach -t %s\n' "$session" "$session"
    return
  fi
  printf -v worker '%q ' /usr/bin/env "DRONE_NAS_ROOT=$NAS_ROOT" "DRONE_MAX_SECONDS=${DRONE_MAX_SECONDS:-14400}" "DRONE_BATCH_SIZE=${DRONE_BATCH_SIZE:-512}" "DRONE_ENVIRONMENT=${DRONE_ENVIRONMENT:-wall}" "DRONE_MAX_STEPS=${DRONE_MAX_STEPS:-}" "DRONE_DASHBOARD_HOST=${DRONE_DASHBOARD_HOST:-}" "DRONE_DASHBOARD_PORT=$PORT" /bin/bash "$ROOT/scripts/studio-start.sh" "$@"
  # Capture the actual pane ID: user base-index settings need not start at zero.
  # The placeholder keeps the pane alive while its retention option is installed.
  pane="$(tmux new-session -d -P -F '#{pane_id}' -s "$session" -c "$ROOT" 'sleep 30')"
  tmux set-option -p -t "$pane" remain-on-exit on
  tmux respawn-pane -k -t "$pane" "$worker"
  printf 'Started %s. Attach: tmux attach -t %s\n' "$session" "$session"
}
case "${1:-help}" in
  dashboard)
    check_dashboard
    export DRONE_DASHBOARD_HOST="$HOST" DRONE_DASHBOARD_PORT="$PORT"
    start_session drone-dashboard _dashboard
    printf 'Dashboard: http://%s:%s/ (subject to tailnet access rules)\n' "$HOST" "$PORT"
    ;;
  train|preflight)
    MODE="$1"
    RUN_ID="${2:-studio-${MODE}-$(date -u +%Y%m%dT%H%M%SZ)}"
    [[ "$RUN_ID" =~ ^[a-zA-Z0-9][a-zA-Z0-9._-]*$ ]] || fail 'Run id must be a single name using letters, digits, dot, underscore or hyphen.'
    check_training
    [[ ! -e "$ROOT/runs/$RUN_ID" && ! -e "$NAS_ROOT/$RUN_ID" ]] || fail "Run already exists: $RUN_ID"
    export DRONE_NAS_ROOT="$NAS_ROOT"
    start_session drone-training _train "$MODE" "$RUN_ID"
    ;;
  check) check_training; check_dashboard; printf 'Dashboard bind: %s:%s\n' "$HOST" "$PORT" ;;
  status)
    if command -v tmux >/dev/null 2>&1; then tmux list-sessions || true; else printf 'tmux is not installed.\n'; fi
    if [[ -x "$PYTHON" ]]; then
      "$PYTHON" - <<'PY'
import json
from pathlib import Path
runs = sorted(Path('runs').glob('*/experiment.json'), key=lambda p: p.stat().st_mtime, reverse=True)
for path in runs[:5]:
    try:
        data = json.loads(path.read_text())
        phases = data.get('phases', [])
        phase = phases[-1] if phases else {}
        print(f"{path.parent.name}: {data.get('status', '?')}; phase={phase.get('name', '?')} ({phase.get('status', '?')}); elapsed={data.get('elapsed_seconds', 0):.1f}s")
        if data.get('error'): print('  ' + data['error'])
    except (ValueError, OSError, TypeError) as exc:
        print(f'{path}: {exc}')
if not runs: print('No experiment records yet.')
PY
    fi
    ;;
  _dashboard)
    check_dashboard
    mkdir -p "$ROOT/.runtime" "$ROOT/runs"
    exec "$PYTHON" -m drone_nav.dashboard --run-root "$ROOT/runs" --host "$HOST" --port "$PORT" >> "$ROOT/.runtime/dashboard.log" 2>&1
    ;;
  _train)
    check_training
    mkdir -p "$ROOT/.runtime/matplotlib" "$ROOT/.runtime/cache"
    export MPLCONFIGDIR="$ROOT/.runtime/matplotlib" XDG_CACHE_HOME="$ROOT/.runtime/cache"
    MODE="${2:?}"; RUN_ID="${3:?}"
    ENVIRONMENT="${DRONE_ENVIRONMENT:-wall}"
    case "$ENVIRONMENT" in
      wall) TRAIN_EPISODES=64; VALIDATION_EPISODES=16; CORRECTION_EPISODES=64; DEFAULT_STEPS=400 ;;
      grove|yard|slalom|mixed) TRAIN_EPISODES=12; VALIDATION_EPISODES=6; CORRECTION_EPISODES=12; DEFAULT_STEPS=1200 ;;
      *) fail "Unknown DRONE_ENVIRONMENT: $ENVIRONMENT" ;;
    esac
    if [[ "$MODE" == preflight ]]; then
      ARGS=(--batch-size 64 --max-seconds 180 --train-episodes 4 --validation-episodes 2 --correction-episodes 4 --warm-epochs 3 --final-epochs 3 --selection-episodes 2 --eval-episodes 2)
    else
      ARGS=(--batch-size "${DRONE_BATCH_SIZE:-512}" --max-seconds "${DRONE_MAX_SECONDS:-14400}" --train-episodes "$TRAIN_EPISODES" --validation-episodes "$VALIDATION_EPISODES" --correction-episodes "$CORRECTION_EPISODES" --warm-epochs 60 --final-epochs 160 --selection-episodes 10 --eval-episodes 20 --eval-start-seed 30000)
    fi
    exec "$PYTHON" -u -m drone_nav experiment --run-dir "$ROOT/runs/$RUN_ID" --nas-root "$NAS_ROOT" --device mps --environment "$ENVIRONMENT" --max-steps "${DRONE_MAX_STEPS:-$DEFAULT_STEPS}" "${ARGS[@]}"
    ;;
  help|-h|--help)
    printf '%s\n' 'Usage: bash scripts/studio-start.sh dashboard|train [run-id]|preflight [run-id]|check|status' 'Settings: DRONE_NAS_ROOT, DRONE_MAX_SECONDS and DRONE_BATCH_SIZE (train only), DRONE_ENVIRONMENT, DRONE_MAX_STEPS, DRONE_DASHBOARD_HOST, DRONE_DASHBOARD_PORT'
    ;;
  *) fail "Unknown action: $1 (use --help)" ;;
esac
