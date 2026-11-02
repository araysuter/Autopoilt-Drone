#!/usr/bin/env bash
set -euo pipefail
# Python 3.10 is an intentionally supported baseline.
ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
PYTHON="${DRONE_PYTHON:-python3.10}"
"$PYTHON" -m venv .venv
if [[ "$(uname -s)" == Darwin ]]; then export CFLAGS="${CFLAGS:-} -Dfdopen=fdopen"; fi
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m pip install --no-deps 'gym-pybullet-drones @ git+https://github.com/learnsyslab/gym-pybullet-drones.git@a8c238c21c7586ee1735bafb358a4d5637402f14'
.venv/bin/python -m pip check
