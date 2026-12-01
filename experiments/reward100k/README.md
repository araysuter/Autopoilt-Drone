# Simulator PPO experiments

Run these scripts in the simulator Python environment with the project package and this experiment directory on `PYTHONPATH`. They require PyTorch, the Bullet simulator, the Stella bridge and its vocabulary. The optional range controller also uses SciPy. From the repository root, activate the simulator environment and run `export PYTHONPATH="$PWD:$PWD/experiments/reward100k"`. Use the script paths under `experiments/reward100k/` or change into that directory after exporting the paths. All output paths below must be new for each run. The approved routes, images and checkpoints belong in the experiment data directory outside Git.

## Prepare inputs

`launch_setback.py --catalog CATALOG --training TRAIN --output LAUNCH` renders the original starts and audits nearby backward positions. Only full launches with excessive near-obstacle coverage and a safe connecting path qualify. Use `LAUNCH/training-routes.json` for training. The solver preserves human-approved points after the added approach. The evaluator can apply the same rule to its actual jittered launch. Recovery and suffix starts preserve their own starting conditions.

`vision_repair.py collect` records the policy's simulated observations and the expert's corrective commands on selected training seeds. `vision_repair.py fit` adapts the control layers with the visual features held fixed. Keep the seeds used for fitting separate from those used to qualify the initializer. Compare matched and substituted RGB streams at fixed telemetry and map history, then check physical flights. Use the full model state from the chosen checkpoint, including its visual normalization statistics. A normalization reset in isolation produced a strong visual response but poor control.

## Run a learner

For a student using RGB, Stella and telemetry, `vision_repair.py collect --teacher lidar` or `--teacher active-depth` records commands from the range controller on the student's own flight prefix. The saved student observations contain RGB, the Stella map and the same 19 telemetry values used by direct PPO. Sensor readings used by the teacher stay outside the student inputs. The collection manifest identifies the teacher, sampler launcher and vocabulary. These options support distilling a range controller into a visual student. Qualification of the teacher alone does not establish the student's flight performance.

The [PPO run guide](PPO_V3.md) covers direct RGB/SLAM and range-assisted policies, device selection, training budgets, checkpoint contracts and metrics.

## Reproduce the penalty comparison

`terminal_smoke_routes.py` builds diagnostic training poses and verifies the same-state teacher and straight-control outcomes. `penalty_smoke.py` runs independent learners initialized from the same checkpoint, then evaluates each deterministically on the same short launches. It holds the collision penalty fixed while varying the exit cost. Always report observed exits in the sampled rollouts. A cost cannot directly influence an arm before an exit is sampled. A short-probe timeout means the policy survived the chosen interval. Full-course and near-goal scoring use separate flights.

## Matched flight evaluation

The December 1 learned full-course comparison used adjusted starts, all 20 development baseline layouts and a 90 s (1,800-step) cap. Run the command from the experiment directory once per checkpoint on the same host and native bridge, choosing a new output directory each time.

```sh
python evaluate_v3.py --device cpu --checkpoint "$SNAPSHOT" --launch setback \
  --scenarios baseline --full-limit 1800 --recovery-limit 1200 \
  --bridge "$BRIDGE" --vocabulary "$VOCABULARY" --output "$EVAL_DIR"
python compare_v3.py "$BASELINE_EVAL/summary.json" "$EVAL_DIR/summary.json"
```

To reproduce the four recovery probes, use `--scenarios cross-track-late-correction near-goal-overshoot --families crate_yard offset_corridor` with the same step limits. For a hybrid benchmark, run the same evaluation once more with `--prior-only` to measure the conventional controller. `--launch historical` reproduces the original start condition. `--diagnostic-routes` evaluates specified training poses separately. Matched physical comparisons count completions, collisions, exits, timeouts and goal closure. The historical index is available in the older overnight evaluator. Choose an imitation initializer from completed matched development evaluations through the requested epoch cutoff. Rank checkpoints by full-course holds first. When every checkpoint has zero full-course holds, rank by recovery holds, then by fewer full-course collisions. Preserve the initializer hash and measure the PPO endpoint on the same host, mapper, physical starts and time limits. Report near-goal and sideways retention separately. Goal closure in the comparison is the best reduction in 3-D goal distance before contact or termination.

`parity.py` measures the map, tracking status and recurrent command differences on identical camera streams. The separate native portable-RANSAC build reduces cross-host initialization differences. A common evaluation bridge and host provide the matched reference across Studio-trained and Ubuntu-trained weights.


## Reward versions

The first Ubuntu experiment used `reward.py`. It credits new best progress along the ordered route, scales safe offset travel to about 95% credit and increases proximity cost inside 0.10 m hull clearance. The later v3.1 experiments use `reward_v3.py` with travel-bounded route projection, discounted potential changes, clearance and boundary buffers, elapsed-time and proximity costs, and terminal holds, collisions and exits. Training receipts identify the active reward by hash. Use the matching reward for each historical reproduction.

## Reproduce the December 1 report

The archived report uses the exact evaluation snapshot that supplied its text and the recorded paths for all twenty baseline layouts. With ReportLab installed, pass the private snapshot to the renderer from the repository root. The renderer checks its SHA-256 digest before drawing the report.

```sh
python experiments/reward100k/diagnostics/dec1_flight_report.py \
    --snapshot "$EVALUATION_SNAPSHOT" --output "$REPORT_DIR/flight-comparison.pdf"
pdftoppm -r 100 -png "$REPORT_DIR/flight-comparison.pdf" "$REPORT_DIR/flight-page"
pdftotext -layout "$REPORT_DIR/flight-comparison.pdf" "$REPORT_DIR/flight-text.txt"
```

Review all 13 pages and their extracted outcomes. To plot the separate reward heat map, pass the private route geometry and matching recorded checkpoint traces to `diagnostics/reward_v3_heatmap.py` using `--geometry`, `--recorded`, `--out` and optionally `--audit`. Store these inputs, generated PDFs and individual flight traces with the private experiment artifacts.


## Audit monocular depth

The RGB-only depth model can be checked independently of steering on eight training layouts. The benchmark compares predicted distances to renderer measurements at matched exposures on teacher-driven trajectories. It reports near-obstacle misses, false blocks and errors by obstacle type. Its input RGB, privileged reference measurements, JPGs and numeric arrays stay in the private output directory.

The benchmark used Transformers 4.52.4 and PyTorch 2.8.0 on a single CPU thread. Supply the local snapshot of `depth-anything/Depth-Anything-V2-Metric-Indoor-Small-hf` at revision `8078d68a9c75a972131914f6afd0c1723be0da7f`. The snapshot directory must retain its revision name. From the repository root with the simulator environment active:

```sh
PYTHONPATH=.:experiments/reward100k OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
    python experiments/reward100k/diagnostics/monocular_depth_benchmark.py \
    --routes "$TRAIN_ROUTES" --weights "$DEPTH_SNAPSHOT" --output "$NEW_AUDIT_DIR"
```

`fpv_depth_trial.py` tests the controller in flight with the predicted depths. That experiment runs model inference on CUDA and uses the historical Ubuntu `linux-stella/run-bridge` and `linux-stella/orb_vocab.fbow` paths. It uses ideal simulator position, attitude and velocity to place observations and obtain the goal. Stella tracking is logged. The measured pose and obstacle inputs are detailed in the [camera navigation comparison](../../docs/CAMERA_ONLY_NAVIGATION.md).


The follow-up field-of-view test uses the same 48 archived RGB exposures and estimates depth again after a central crop. To compare the common bearings, run `python experiments/reward100k/diagnostics/monocular_fov_ablation.py --frames "$AUDIT_DIR" --weights "$DEPTH_SNAPSHOT" --output "$NEW_CROP_RECEIPT"` with the same environment. To evaluate the crop in closed loop, run `python experiments/reward100k/diagnostics/cropped_depth_flights.py --indices 4 11 13 0 --weights "$DEPTH_SNAPSHOT" --output "$NEW_FLIGHT_DIR"` from the repository root on the Ubuntu/CUDA simulator with the same bridge, vocabulary, and launch conditions. These four prespecified layouts are a subset of the twenty baseline development layouts.

The three-page camera explainer reads the completed twenty-layout development flight receipt, the forty-eight-frame training audit and the registered launch images. The JPG and NPZ correspond to the same teacher-driven exposure at step zero in Staggered Poles (training seed 1840001). The renderer verifies the input images and the audit. ReportLab's built-in Helvetica fonts work on every host. Supply `--font-dir` pointing to Arial.ttf and Arial Bold.ttf to reproduce the original typography.

```sh
python experiments/reward100k/diagnostics/dec1_camera_report.py \
    --trial "$COMPLETE_CAMERA_FLIGHTS" --audit "$AUDIT_DIR/receipt.json" \
    --rgb "$AUDIT_DIR/1840001-000.jpg" --depth-pair "$AUDIT_DIR/1840001-000.npz" \
    --output "$REPORT_DIR/camera-navigation.pdf"
pdftoppm -r 100 -png "$REPORT_DIR/camera-navigation.pdf" "$REPORT_DIR/camera-page"
pdftotext -layout "$REPORT_DIR/camera-navigation.pdf" "$REPORT_DIR/camera-text.txt"
```
