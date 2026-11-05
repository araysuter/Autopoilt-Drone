# Novel scene development protocol

`novel48-layout-color-v1` is a separate evaluation environment, not a change to the training contract. The existing20 scene families use48 new geometry seeds, reordered family assignments,24 corrective-geometry cases,24 exact Y reflections, and three new color palettes (16 cases each). Reflection includes spawn Y jitter and yaw. Camera, RGB224/state13/previous-action9 inputs, waypoint outputs,10Hz planner,80Hz tracker and240Hz physics are unchanged. Geometry, family, palette and teacher status never enter the learned policy.

- Development: **960000–960047**, reused openly for iteration. All20 families appear at least twice; eight predeclared families appear three times.
- Sealed final: **970000–970047**, descriptors only until a written candidate freeze. Creation of a manifest does not generate its geometry. Development validation does not read the final manifest file.
- Existing final **700120–700199** stays reserved and untouched. Historical/train/validation exclusions are supplied through an immutable seed-list reference and rechecked against full checkpoint ancestry at evaluation.

Keep all JSON/report artifacts below `.runtime`, outside Git. Run preparation again in the isolated Studio evaluation checkout so registered absolute paths belong to Studio. Do not change the active training checkout.

```sh
.venv/bin/python -B scripts/evaluate-novel-scenes.py prepare \
  --exclusions /absolute/historical-and-training-reservations.json \
  --output-dir /absolute/runtime/novel48-v1

.venv/bin/python -B scripts/evaluate-novel-scenes.py smoke \
  --manifest /absolute/runtime/novel48-v1/development-manifest.json \
  --teacher-flights 4 --output /absolute/runtime/novel48-v1/cpu-smoke.json
```

Smoke is CPU-only: all 48 static grid/canonical-teacher routes, 432 sampled spawn checks plus 48 actual deterministic spawn checks, then four rendered canonical expert flights. It performs no Torch/MPS inference. Use `--teacher-flights 48` for full physical expert qualification of all 48 development cases; `0` runs four initial renders only. Sampled checks do not certify every point in the continuous spawn square. Static reachability is reported separately from physical teacher success. Failed cases remain in the report; no course is silently replaced.

After training stops and selected checkpoint copies/SHAs are frozen, use a new isolated evaluation checkout containing these adapters and **byte-identical training-bound inference files**:

```sh
.venv/bin/python -B scripts/evaluate-novel-scenes.py evaluate \
  --registration /absolute/runtime/novel48-v1/registration.json \
  --manifest /absolute/runtime/novel48-v1/development-manifest.json \
  --checkpoint /absolute/immutable-candidate.pt --checkpoint-sha256 CHECKPOINT_SHA \
  --loader-commit EVALUATION_COMMIT --policy learned \
  --first-index 0 --count 12 --max-seconds 900 --max-steps 4800 \
  --output /absolute/runtime/novel48-v1/learned-00-11.json
```

Use `--policy frozen_parent` with the same carrier checkpoint for original-parent controls. Every parent tensor is compared with the original checkpoint; reports distinguish the evaluated parent SHA from the carrier checkpoint SHA and describe the parent as a single-frame policy. Other chunks are indices12/24/36 with count12. `--resume` reuses only complete rows with matching checkpoint, source, registration, manifest, subset and settings identity; partial flights restart. Keep terminal failures. Set process-group watchdogs outside the CLI for hard wall caps and bound concurrent MPS workers. The CLI itself has a finite rollout wall budget and60simseconds per flight.

Reports use `novel48-evaluation-v1`, with normal scores, per-family/palette/geometry/reflection groups, every episode descriptor, actual geometry/appearance hashes, row hashes, and source/checkpoint/reference/tensor proofs. `evaluated_policy_checkpoint_sha256` identifies the actor; `checkpoint_sha256` identifies its carrier. `validate_report(report, identity, cases)` checks row identity/hash consistency. The coordinator must verify source/checkpoint flags and aggregate all48 unique indices before claiming a complete suite. Parent controls can be reused only with their original report identities retained and the parent tensors/source/course/settings revalidated. Keep this suite separately labeled from earlier40-course results.

The original checkpoint validator runs unchanged against its original environment metadata and inference hashes. The adapter records the new loader revision and source hashes separately. Its base split proof is explicitly `development`; a separate external-protocol proof excludes ancestral train/validation/retired seeds and other consumed history. Reuse of the same registered development block is allowed and explicitly reports development/selection overlap; final evaluation excludes all consumed history. It never inserts 970000 into the old checkpoint’s reserved-test metadata.

Before any final geometry is generated, require `--freeze-record /absolute/freeze.json` and the registered held-out manifest. The record uses schema `novel48-candidate-freeze-v1` and binds:

- `checkpoint_sha256`, `final_manifest_content_sha256`, `development_manifest_content_sha256`;
- `registration_reference: {path, sha256}` and `loader_identity_sha256` (canonical SHA of `loader_identity()`);
- `root_selection_confirmed`, `training_stopped`, `settings_frozen`, all true; timezone-aware `frozen_at_utc`;
- `development_reports`, nonempty `{path, sha256}` references to complete, verified48-row development reports, including the exact selected learned checkpoint. Chunk reports need a validated complete merge first.

The canonical registration binds both manifest paths/byte hashes and original exclusions. A single atomic `held_out-opened.json` beside that registration binds one selected candidate/decision. Its original-parent control uses the same carrier/freeze; another candidate requires retiring the used test to development and registering a **new version and fresh seed block**. Final partial resumes retain the same identities. No final geometry is constructed by the tests.

Continue in reviewed training blocks while development outcomes improve across families/shifts and parent-skill retention holds.40/48 is a rough milestone, not a universal pass threshold. Freeze one candidate only after strong, stable development results and a root decision, then use the sealed48 once. Any test results that guide future model choices become development evidence; never silently reuse them as unseen tests.
