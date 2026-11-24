# Offline monocular OpenVINS replay

This adapter runs OpenVINS v2.7 on simulator captures created by
`python -m drone_nav.vio_capture`. It reads only `sensors.npz`. The upstream
estimator receives an OpenCV grayscale decode of each archived JPEG and all
IMU samples through that exposure. Output poses use metric optical-camera
coordinates (right, down, forward) in the estimator's local world frame.

On Apple Silicon with Xcode command-line tools, micromamba and a Python with NumPy,
choose a new absolute scratch directory and set `WORK` to its path. Set
`CAPTURE` to an exported sensor bundle.

```sh
mkdir -p "$WORK"
export MAMBA_ROOT_PREFIX="$WORK/package-cache"
micromamba create -y -p "$WORK/deps" -f native/openvins_replay/osx-arm64.lock
bash native/openvins_replay/build.sh "$WORK" "$WORK/deps"
python native/openvins_replay/prepare.py "$CAPTURE" "$WORK/src" "$WORK/input"
export OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
"$WORK/build/replay" "$WORK/input" "$WORK/poses.csv"
"$WORK/build/replay" "$WORK/input" "$WORK/poses-paced.csv" --paced
```

The configuration starts from the pinned EuRoC estimator settings. It enables
monocular dynamic initialization, fixes the supplied calibration and uses
single-threaded OpenCV and initialization optimization. IMU noise settings are
the upstream EuRoC filter assumptions. The simulator capture supplies its own
noise, camera intrinsics, camera-to-body transform and observed IMU rate.
Initialization receives only the recorded motion. Rows with lineage -1 include
initialization time in the coverage denominator. Lineage 0 means the initialized
filter updated the pose timestamp. It does not attest to the number of tracked
features or constrain accumulated drift.

Timing includes IMU ingestion, disk JPEG decode, image processing and filter
updates. In paced mode each camera update becomes eligible at its simulated
exposure time. Completion lag measures wall time from that exposure to filter
completion. Unpaced replays report NaN for completion lag. The process logs
elapsed replay wall time separately from estimator startup and capture preparation.
