# Stella SLAM training and Full60 development evaluation

The learner starts from the Recovery96 epoch-five checkpoint with the historical Full60 development index of 60.25. Its required SHA-256 is `b4c3840e7500985bb25192a425f9359c1c0d62ed967b674817cb81c15a3ff0ac`. The new run transfers every learned tensor, replaces the telemetry normalization buffer for the new IMU units, and starts fresh AdamW and RNG state. All parameters receive gradients, including LeViT, the visual projection, telemetry, map encoder, GRU, and velocity/yaw head. BatchNorm running statistics remain fixed.

The collector feeds each Stella process consecutive observations from the same simulated exposure as the policy's downsampled RGB224 image. The model consumes the authored camera calibration's causal, binary `3×224×224` monocular raster and a 13-element vector containing the fixed launch-frame target, specific force, estimated roll/pitch, and gyro, with yaw and altitude masked. The existing simulated low-level velocity controller executes the learner's horizontal velocity and yaw-rate commands. Privileged physics and approved waypoints support demonstration collection and outcome measurement.

Training requires the complete reviewed catalog and hash-verified real-time replay manifests under `train/`, `validation/`, and `development/`. The 203 train flights enter chronological truncated backpropagation, and the 140 validation flights enter offline action-loss measurement. Each run selects one Stella camera, bridge binary, and vocabulary matching all three manifests. Physical qualification is required for every flight. Short cold starts and longer tracking-degraded runs retain the observed binary rasters, including all-zero rows while tracking is unavailable. The coverage report gives control, tracking, lineage, and cadence counts for each split. Development teacher payloads enter provenance checks, and autonomous development flights independently render their own observations.

On the Studio, the existing simulation environment supplies PyTorch 2.8.0 and the LeViT runtime overlay supplies timm and torchvision. Use strict MPS with fallback disabled.

```sh
PYTHONPATH="$HOME/ai/drone-levit-001/.runtime/model-deps${PYTHONPATH:+:$PYTHONPATH}" \
PYTORCH_ENABLE_MPS_FALLBACK=0 \
"$HOME/ai/drone-model/.venv/bin/python" -m drone_nav.real_slam_training \
  --catalog "$CATALOG" --data "$DATASET_ROOT" --output "$LOCAL_RUN" \
  --parent "$RECOVERY96_EPOCH_005" --bridge "$STELLA_BRIDGE" \
  --vocabulary "$STELLA_VOCABULARY"
```

The default schedule is 50 epochs. A completed epoch writes an immutable checkpoint, its SHA-256 receipt, and a latest pointer. `--resume` takes that latest checkpoint and the same data, source, and model configuration. An interrupted development evaluation can retry into a distinct artifact. `--nas` optionally mirrors artifacts to a verified mounted and authorized run directory. `--wall-seconds` optionally limits cumulative elapsed time. Whole-host swap counters appear in status and receipts. The learner has a per-process MPS memory cap.

Every fifth epoch runs the registered Full60 development suite with Stella paced at 20 Hz and the same replay configuration, including fixed initializer seed, a two-second initialization anchor, reset after one second of sustained loss, and three consecutive observations to confirm tracking, and an independently reset recurrent state and mapper for each flight. The 20 baseline, 20 near-goal-overshoot, and 20 cross-track-late-correction cases use the corresponding historical physical starts, timeouts, and stopped-goal criterion. The historical score assigns 1 for success, .1 for exit, .05 for timeout, and 0 for collision, aggregated at 70%, 15%, and 15% for the three cohorts. The old 60.25 reference used a simulated low-drift VIO surrogate and an earlier camera appearance. Results keep that observation-domain difference visible alongside the shared physical task and index. The best-flight pointer derives from completed autonomous suites, and the best-validation pointer tracks offline action MSE.
