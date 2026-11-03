# Paired appearance control, development only

Purpose: separate the effect of the new color palettes from layout difficulty on a small predeclared simulator subset. Full novel48 results are not yet known when this diagnostic is prepared. No cause is inferred from partial scores.

The twelve indices are **0,4,8,12,16,20,24,28,32,36,40,44** from the existing registered development manifest. They are all base geometry without reflection, so the unchanged `PlannerEnv` produces exactly the same scene, seeded pose/jitter, camera, physics, state and tracker as `NovelSceneEnv`, with the original `scene_appearance(seed,family)` colors. No renderer recoloring or global monkeypatch is used. The original function supplies ground, per-object colors, tree crowns and goal-marker color. Each shifted-palette group contributes four cases. This subset does not cover corrective or mirrored layouts.

`drone_nav/appearance_control.py` is a separate adapter. It preserves the three running novel modules and records their source bytes, the diagnostic module hash and its new loader revision separately. Twelve CPU tests compare exact geometry/raw state/state13, changed RGB, every object/crown/ground/goal color, and eight identical public tracker commands. They do not run learned policies or save flight datasets.

Prepare only in the new isolated diagnostic checkout; keep the original registered manifest and registration paths:

```sh
.venv/bin/python -B -m drone_nav.appearance_control prepare \
  --manifest /absolute/novel48-v1/development-manifest.json \
  --registration /absolute/novel48-v1/registration.json \
  --output /absolute/diagnostic/predeclared-plan.json
```

After the entire 96/144-flight benchmark ends, root reviews the completed evidence and authorizes the twelve additional original-appearance parent controls. No additional shifted flights are needed. Then:

```sh
.venv/bin/python -B -m drone_nav.appearance_control evaluate --execute \
  --manifest /absolute/novel48-v1/development-manifest.json \
  --registration /absolute/novel48-v1/registration.json \
  --benchmark-directory /absolute/completed-novel-benchmark \
  --loader-commit DIAGNOSTIC_CHECKOUT_COMMIT --max-seconds 600 \
  --output /absolute/diagnostic/original-appearance-parent.json
```

The completed benchmark directory must contain its original `frozen-plan.json`, verified complete `novel-development.json`, merged `parent-evaluation.json`, and immutable `checkpoints/parent.pt` carrier. The adapter checks all policy groups finished, binds benchmark file hashes, verifies the same manifest and original source bytes, restores the carrier’s original parent, and compares every parent tensor with checkpoint `4c007…`. Inference is strictly Studio MPS, single-frame original parent only. Geometry must match each existing shifted row; actual appearance must match the original palette function. Geometry, palette IDs and teacher outputs never enter the student.

Reports preserve all twelve original outcomes and reference the exact twelve shifted-row hashes, with success/collision/bounds/timeout rates and paired success transitions. The `palette` descriptor remains the paired shifted-group name; `appearance_condition` and the actual appearance hash identify the intervention. Source/checkpoint/reference/tensor hashes are rechecked afterward. Partial/failing flights remain visible; a partial report does not count as a complete diagnostic. Use a process-group watchdog around the bounded CLI; no automatic retries or candidate selection.

Interpretation is limited to these twelve base, unreflected simulated layouts and these two appearance conditions. Improvement would support an appearance-sensitivity hypothesis; failure under both would leave layout/control or other causes open. It would not establish real-world generalization. Neither sealed-final block is accessed. Any future model change based on these results uses development evidence.
