# MobileNet waypoint planner

Run all commands on the Mac Studio in `~/ai/drone-model`. Download requirements and ImageNet weights directly there. This is simulator-only imitation learning; no real-drone interface is implemented.

## Model and control

- MobileNetV3-Large ImageNet V2 features plus a spatial 2×2 pool and a 512-unit waypoint head: 4,949,817 parameters.
- One uint8 224×224 RGB image and 13 telemetry values (goal displacement, velocity, attitude, angular velocity, altitude) predict three world-relative XYZ waypoints.
- Camera/planner: 10 Hz. Mathematical waypoint tracker: 80 Hz. Physical PID: 240 Hz. The tracker uses telemetry and the predicted waypoints, not privileged obstacle geometry.
- First 20 epochs train the new head; the remaining 80 also fine-tune the final three backbone blocks. Batch-normalization running statistics remain frozen.
- Camera: 90-degree pinhole, JPEG quality 85. No fisheye/horizon warp or temporal memory yet.

## Demonstrations and training

```bash
.venv/bin/python -m pip install -r requirements-planner.txt
.venv/bin/python scripts/benchmark-planner.py --batches 32 64 128 256 512 --iterations 8
.venv/bin/python -m drone_nav.planner_data --output data/planner-v1-train --split train --start-seed 0 --episodes 24 --environment mixed
.venv/bin/python -m drone_nav.planner_data --output data/planner-v1-validation --split validation --start-seed 1000 --episodes 6 --environment mixed
```

Each episode is a physical expert flight through a seeded grove, yard or slalom scene. Expert geometry supplies labels only. Inspect every manifest episode's `outcome` and `teacher_brake_samples` before training. The collector's 60-second default is simulated time per episode. Training and validation seeds must be disjoint, with matching environment-family coverage. These are modest synthetic datasets, not evidence of broad outdoor generalization.

After verifying the NAS is mounted, choose a fresh run directory and use a detached tmux session:

```bash
.venv/bin/python -m drone_nav.planner_training \
  --train-data data/planner-v1-train/manifest.json \
  --val-data data/planner-v1-validation/manifest.json \
  --run-dir runs/studio-mobilenet-001 \
  --epochs 100 --warmup-epochs 20 --batch-size 256 \
  --max-seconds 14400 --nas-root /Volumes/ML_Checkpoints/drone-model
```

The Studio benchmark measured batches 256 and 512 near the throughput plateau; use actual training throughput and validation to assess the choice. A larger batch is not automatically better. The trainer requires MPS for real runs, saves locally before mirroring to the mounted NAS, and stops at 100 epochs or its cumulative four-hour cap. It does not silently switch to CPU. The existing read-only Tailscale dashboard discovers the new run and charts per-epoch losses.

To resume, repeat the exact training configuration and add `--resume runs/studio-mobilenet-001/latest.pt`. Preserve the source revision, dataset hashes and batch size. Resume restores optimizer, random state and the partially completed epoch. `best.pt` selects the lowest validation waypoint MSE; `latest.pt` is the recovery checkpoint. Validation MSE is prediction error, not navigation success.

## Learned navigation evaluation

```bash
.venv/bin/python -m drone_nav.planner_evaluate --help
```

Use held-out seeds (development: 20000 onward; final: 30000 onward), all three scene families, and the selected checkpoint. Export an actual learned-policy camera/spectator replay with `--video`. Reports record checkpoint hashes, scene identities, success/collision metrics and whether evaluation finished. Keep teacher previews distinct from learned-policy videos. Run blank/shuffled-image comparisons separately to test reliance on vision.

Completed, evaluated runs can be backed up with `scripts/backup-hf.py`; its default is a dry run. Root planner checkpoints require a complete evaluation matching the exact selected checkpoint hash. Keep datasets, checkpoints, credentials and generated videos out of Git.

## Larger, versioned dataset

The separate `diverse20-v1` suite adds 20 named physical layouts, seeded obstacle colors, sizes and ordering, and varied start/goal positions. All retain the same 224px/10 Hz observation and waypoint tensor contract. Legacy `outdoor-v1` datasets and checkpoints remain supported.

```bash
.venv/bin/python -m drone_nav.planner_data \
  --suite diverse20-v1 --split train --start-seed 100000 \
  --episodes 500 --workers 4 --corrective-episodes 100 \
  --correction-checkpoint runs/studio-mobilenet-001/best.pt \
  --teacher-probability .75 --output data/diverse20-train-500
.venv/bin/python -m drone_nav.planner_data \
  --suite diverse20-v1 --split validation --start-seed 200000 \
  --episodes 100 --workers 4 --output data/diverse20-validation-100
```

The first 400 training flights follow the expert; the final 100 mix expert and prior-policy behavior, always recording expert labels at the current observation. Corrective-policy inference is on the CPU during collection; learning remains on Studio MPS. Each split is balanced over the 20 layouts. Collection records failures rather than silently replacing them. Use the explicit `--exclude-failed-experts` training/benchmark option to omit failed expert episodes while retaining corrective examples; the original archived dataset remains intact and selection is audited in the run.

Per-episode commits and hashes support `--resume` with identical collection options and source. Do not change the collector sources or checked-out revision until collection is complete or safely resumed.

Compare `scripts/benchmark-planner.py` with both manifests, `--data-residency ram` and `--data-residency compressed-ram`, `--exclude-failed-experts`, and fresh `--output` paths. Both modes hold the full dataset in RAM. The latter uses lossless zlib storage and decodes only each selected batch; no pixels or labels change. Scores include batch preparation, GPU forward/backward and optimization. Choose measured throughput among safe candidates, not batch size alone.

Real training accepts the same explicit residency/selection options. The macOS memory guard keeps an OS reserve and checkpoints/stops on new swap activity, excessive compressor growth or unsafe memory pressure. Existing swap is recorded as baseline. This is monitoring and conservative allocation, not an OS guarantee that no other process can cause swapping. Do not disable macOS swap or stop unrelated workloads implicitly.

Versioned NAS and private bucket archives are documented in [dataset backups](DATASET_BACKUP.md). They retain every collected episode, its exact source arrays and outcome, manifests, and source identity. Future datasets use new content-addressed versions; never overwrite a completed version.
