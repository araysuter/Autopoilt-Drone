#!/usr/bin/env bash
set -euo pipefail
# Python 3.10 is an intentionally supported baseline.
ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
check_version() {
  "$1" -c 'import sys; sys.exit(0 if sys.version_info[:2] == (3, 10) else "Setup requires Python 3.10; found " + sys.version.split()[0])'
}
if [[ -e .venv || -L .venv ]]; then
  if [[ ! -x .venv/bin/python ]]; then
    printf '%s\n' 'Existing .venv has no executable Python; repair or move it before setup.' >&2
    exit 1
  fi
  check_version .venv/bin/python
  .venv/bin/python -c 'import sys; sys.exit(0 if sys.prefix != sys.base_prefix else "Existing .venv/bin/python is not a virtual environment")'
else
  PYTHON="${DRONE_PYTHON:-python3.10}"
  if ! command -v "$PYTHON" >/dev/null 2>&1; then
    printf 'Python not found: %s. Install Python 3.10 or set DRONE_PYTHON to its executable.\n' "$PYTHON" >&2
    exit 1
  fi
  check_version "$PYTHON"
  "$PYTHON" -m venv .venv
fi
if ! .venv/bin/python -m pip --version >/dev/null 2>&1; then
  .venv/bin/python -m ensurepip --upgrade
fi
if [[ "$(uname -s)" == Darwin ]]; then export CFLAGS="${CFLAGS:-} -Dfdopen=fdopen"; fi
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m pip install --no-deps 'gym-pybullet-drones @ git+https://github.com/learnsyslab/gym-pybullet-drones.git@a8c238c21c7586ee1735bafb358a4d5637402f14'
.venv/bin/python -m pip check
