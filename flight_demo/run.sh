#!/bin/bash
set -eu
cd "$(dirname "$0")/.."
assets="$PWD/.flight-demo/d335cac9785fa38a834cd69f41a184b53446d4d9"
bridge="${STELLA_SLAM_BRIDGE:-$PWD/.flight-demo/stella/build-bridge/drone-stella-bridge}"
if [[ ! -x "$bridge" || ! -f "$assets/policy.pt" ]]; then
  echo 'Run bash flight_demo/setup.sh first.' >&2
  exit 1
fi
export PYTHONPATH="$assets/runtime:$assets/runtime/experiments/reward100k${FLIGHT_PYTHON_DEPS:+:$FLIGHT_PYTHON_DEPS}"
export OMP_NUM_THREADS=1
echo "Flight deck at http://${DEMO_BIND:-127.0.0.1}:${DEMO_PORT:-8790}"
python_bin="$(.venv/bin/python -c 'import os, sys; print(os.path.join(os.path.realpath(sys.prefix), "bin", "python"))')"
exec "$python_bin" flight_demo/server.py --weights "$assets/policy.pt" --depth "$assets/depth" --bridge "$bridge" --vocab "$assets/orb_vocab.fbow" --bind "${DEMO_BIND:-127.0.0.1}" --port "${DEMO_PORT:-8790}"
