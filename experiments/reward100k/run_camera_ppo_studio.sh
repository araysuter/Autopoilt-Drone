#!/bin/bash
# A pinned Studio environment supplies these paths. Rerun with --resume to restore
# the last optimizer checkpoint and begin fresh simulator episodes.
set -eu
: "${PYTHON:?}" "${CAMERA_WEIGHTS:?}" "${INITIALIZER:?}" "${ROUTES:?}" "${ADVANCED_ROUTES:?}" "${STELLA_BRIDGE:?}" "${STELLA_VOCABULARY:?}" "${RUN_DIR:?}"
exp="$(cd "$(dirname "$0")" && pwd)"
export PYTHONPATH="$exp/../..:$exp${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
export PYTORCH_ENABLE_MPS_FALLBACK=0 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false
ulimit -n 4096
exec /usr/bin/caffeinate -i "$PYTHON" "$exp/ppo_v3.py" --device mps \
  --checkpoint "$INITIALIZER" --routes "$ROUTES" --advanced-routes "$ADVANCED_ROUTES" \
  --depth-weights "$CAMERA_WEIGHTS" --bridge "$STELLA_BRIDGE" --vocabulary "$STELLA_VOCABULARY" \
  --action-prior camera-map --residual-scale .1 --depth-interval 4 --streams 4 --rollout 128 \
  --starts mixed --sequence 16 --sequences-per-minibatch 4 --passes 2 \
  --max-episode-steps 3600 --advanced-episode-steps 5200 --wall-hours 10 \
  --steps 2500000 --checkpoint-every 20 --output "$RUN_DIR" "$@"
