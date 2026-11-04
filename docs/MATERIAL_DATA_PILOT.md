# Small material-randomization data pilot

The collector-only source is pinned at `1cc0f1f6ddc18c8f96893a8eedb1f16fdab8e01c`. It adds three modules and tests; existing collector, simulator, teacher, model and cache files are unchanged. Training is a separate reviewed step.

`episode-independent-materials-v1` samples ground, individual objects, individual tree crowns and goal colors from separate keyed HSV streams. Materials remain fixed for an episode and satisfy explicit ground-contrast limits. Geometry, family and goal direction do not select colors. The sampler does not copy evaluation palettes. Colors are applied before the first camera frame through visual-shape changes only; RGB224/state13, actual previous-action9,80Hz commands,10Hz observations,240Hz physics, masks and all15 raw arrays retain their contracts.

The fixed plan has40 training student flights (two per family, one base/one corrective) and20 validation student flights (one per family,10base/10corrective). Proposed seeds840000–840039 and940000–940019 must pass the complete ancestry/reservation audit. The actor is immutable original parent `4c007…`; the unchanged canonical teacher labels every actual student state. Failed observations and invalid-label masks remain in the data. All appearances of any geometry share its `family:seed` split group. Evaluated/sealed600*/650*/700*/960*/970* courses and pilot seeds remain excluded.

New identities are `planner-material-dagger-dataset-v1` and `planner-material-dagger-collection-v1`; the unchanged raw-array schema remains explicit. The only environment-metadata change is `appearance_version`. Each episode binds its appearance seed, full material assignment/hash, rendered outcome material hash, immutable plan and source snapshots. The separate cache adapter must validate this material provenance and encode actual new RGB; no cached-feature noise or old-header rewrite substitutes for new images.

The prepared Studio paths are:

- Source: `/Users/generator/ai/drone-material-collect`
- Plans/reservations: `.runtime/material-pilot-001/plans/{train,validation}-plan.json` and `.runtime/material-pilot-001/reservations.json`
- Data: `datasets/material-pilot-001/{train,validation}`
- Preflight evidence: `.runtime/material-pilot-001/preflight-001/`

The two-flight preflight runs one training and one validation flight, each with its full immutable plan and `--max-new-episodes 1`. Both manifests correctly remain `collecting`. Validate them using `validate_material_manifest(path, check_hashes=True, require_complete=False)`; do not rewrite completion to satisfy a cache CLI. Root must review these actual arrays/source/teacher checks before resuming the remaining39+19 flights.

The collection command, from the pinned Studio checkout, is:

```sh
.venv/bin/python -B -m drone_nav.material_collection collect \
  --output datasets/material-pilot-001/train \
  --flight-plan .runtime/material-pilot-001/plans/train-plan.json --split train \
  --reservations .runtime/material-pilot-001/reservations.json \
  --parent-checkpoint /Users/generator/ai/drone-model/runs/studio-diverse20-001/best.pt \
  --parent-sha256 4c00761799d5dd8f5bad4cea8f8906fadb604232a90e2ddd490b63aa77f6aefd \
  --teacher-quality-report /Users/generator/ai/drone-recovery/.runtime/recovery-round-002/teacher-quality-002.json \
  --teacher-quality-sha256 f812c7ba0d43c48966de77f1214eba7d0d342ab329056ce7cc2c52c2a010398d \
  --max-new-episodes 1 --max-wall-seconds 120
```

Use the matching validation paths/split for its one-flight preflight. After approval, use explicit `--resume`, remove `--max-new-episodes`, and enforce one shared900-second process-group watchdog across both splits. Every flight is capped at4800 tracker steps =60simseconds. Atomic completed episodes are validated and reused, never recollected; missing material metadata after an interrupted commit is reconstructed only from immutable plan/rendered outcome identity without rewriting arrays. Teacher/source mismatches fail visibly.

Worst-case RGB is about5.4GB for60full-length flights, plus small state/action arrays. Start with the two-flight preflight, then the bounded60-flight pilot; inspect valid endpoints, failure coverage, full-array/causal/source checks and actual RGB→MPS-feature parity before training or scaling. Existing data/checkpoints remain intact. Simulator results do not establish real-flight generalization.
