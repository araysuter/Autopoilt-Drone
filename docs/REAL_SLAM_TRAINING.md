# Stella SLAM training and Full60 development evaluation

The learner starts from the Recovery96 epoch-five checkpoint with the historical Full60 development index of 60.25. Its required SHA-256 is `b4c3840e7500985bb25192a425f9359c1c0d62ed967b674817cb81c15a3ff0ac`. The new run transfers every learned tensor, replaces the telemetry normalization buffer for the new IMU units, and starts fresh AdamW and RNG state. All parameters receive gradients, including LeViT, the visual projection, telemetry, map encoder, GRU, and velocity/yaw head. BatchNorm running statistics remain fixed.

The collector feeds each Stella process consecutive observations from the same simulated exposure as the policy's downsampled RGB224 image. The dataset stores a causal, binary `3×224×224` monocular raster. The policy uses that raster at the selected map size and a 13-element vector containing the fixed launch-frame target, specific force, estimated roll/pitch, and gyro, with yaw and altitude masked. The existing simulated low-level velocity controller executes the learner's horizontal velocity and yaw-rate commands. Privileged physics and approved waypoints support demonstration collection and outcome measurement.

Training requires the complete reviewed catalog and hash-verified real-time replay manifests under `train/`, `validation/`, and `development/`. The 203 train flights enter chronological truncated backpropagation, and the 140 validation flights enter offline action-loss measurement. Each run selects one Stella camera, bridge binary, and vocabulary matching all three manifests. Physical qualification is required for every flight. Short cold starts and longer tracking-degraded runs retain the observed binary rasters, including all-zero rows while tracking is unavailable. The coverage report gives control, tracking, lineage, and cadence counts for each split. Development teacher payloads enter provenance checks, and autonomous development flights independently render their own observations.

On the Studio, the existing simulation environment supplies PyTorch 2.8.0 and the LeViT runtime overlay supplies timm and torchvision. Use strict MPS with fallback disabled.

```sh
PYTHONPATH="$HOME/ai/drone-levit-001/.runtime/model-deps${PYTHONPATH:+:$PYTHONPATH}" \
PYTORCH_ENABLE_MPS_FALLBACK=0 \
"$HOME/ai/drone-model/.venv/bin/python" -m drone_nav.real_slam_training \
  --catalog "$CATALOG" --data "$DATASET_ROOT" --output "$LOCAL_RUN" \
  --parent "$RECOVERY96_EPOCH_005" --bridge "$STELLA_BRIDGE" \
  --vocabulary "$STELLA_VOCABULARY" --map-size 96 --epochs 50
```

The default schedule is 50 epochs. A completed epoch writes an immutable checkpoint, its SHA-256 receipt, and a latest pointer. `--resume` takes that latest checkpoint and the same data, source, and model configuration. An interrupted development evaluation can retry into a distinct artifact. `--nas` optionally mirrors artifacts to a verified mounted and authorized run directory. `--wall-seconds` optionally limits cumulative elapsed time. Whole-host swap counters appear in status and receipts. The learner has a per-process MPS memory cap.

Every fifth epoch runs the registered Full60 development suite with Stella paced at 20 Hz and the same replay configuration, including fixed initializer seed, a two-second initialization anchor, reset after one second of sustained loss, and three consecutive observations to confirm tracking, and an independently reset recurrent state and mapper for each flight. The 20 baseline, 20 near-goal-overshoot, and 20 cross-track-late-correction cases use the corresponding historical physical starts, timeouts, and stopped-goal criterion. The historical score assigns 1 for success, .1 for exit, .05 for timeout, and 0 for collision, aggregated at 70%, 15%, and 15% for the three cohorts. The old 60.25 reference used a simulated low-drift VIO surrogate and an earlier camera appearance. Results keep that observation-domain difference visible alongside the shared physical task and index. The best-flight pointer derives from completed autonomous suites, and the best-validation pointer tracks offline action MSE.


## Comparing 96×96 and 224×224 maps

The Studio runs two independent 50-epoch experiments in sequence. The first pools binary presence per channel over nonoverlapping cells covering the original field of view and sends the resulting 96×96 map to the first convolution. The second uses the saved 224×224 map directly. Both use the original Recovery96 epoch-five weights, a fresh optimizer, the same seed and approved split manifests, and the same 448×448 camera input to Stella. The policy's RGB input stays at 224×224. Outputs go in `train-map96-50` and `train-map224-50`. To resume, use the selected arm’s own latest checkpoint and map size.

The Studio training dashboard compares the Full60 development index on a 0–100 scale at epochs 5, 10, 15, 20, 25, 30, 35, 40, 45, and 50. The two map sizes use the same historical scoring formula. The 60.25 parent score is a historical reference measured with the earlier observation pipeline. Each new score comes from autonomous simulator flights with the selected map resolution.

The queue accepts `--batch-size`, `--initial-batch-epochs`, and `--loader-workers`. Both map sizes use batch two for the specified initial epochs, then switch to the selected batch size. Each epoch receipt records its batch size. This permits resuming the initial Studio run while giving the second arm the same optimization schedule. Chunk length stays at 32. Worker threads prepare complete flights on the CPU in advance and deliver them in seeded batch order. The Studio comparison uses a zero-byte persistent episode cache. If a worker-enabled run encounters an MPS out-of-memory error, the queue records the failure and retries once with synchronous loading from its latest completed epoch.

The queue option `--eval-workers N` runs up to four independent simulator flights from the same evaluation checkpoint at once. Each worker uses the arm’s map resolution, its own simulator, recurrent state, and native Stella mapper. The evaluator retains the 20 Hz simulation timestamps and records wall-clock lag for each flight. A retry can reuse completed flights after checking their checkpoint, registration, and traces. Partial results show the number of completed cases on the dashboard. The index becomes available when all 60 cases finish.
