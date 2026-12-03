#!/bin/bash
set -eu
cd "$(dirname "$0")/.."
bash scripts/setup.sh
.venv/bin/python -m pip install 'opencv-python-headless==4.12.0.88' 'huggingface_hub>=0.34,<1'
.venv/bin/python flight_demo/fetch.py
if [ -z "${STELLA_SLAM_BRIDGE:-}" ]; then
  bash native/stella_bridge/build-macos-arm64.sh "$PWD/.flight-demo/stella"
fi
