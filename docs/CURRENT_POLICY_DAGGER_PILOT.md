# Current-policy DAgger material pilot

This isolates a data change. The frozen epoch6 behavior policy (`0de2099d…`) runs its native128-observation/action9 session on new training and validation geometry. The unchanged canonical teacher labels actual student positions; it does not control these60 flights or enter student inputs. There is no loss, architecture, trainer-quota or old-source change.

The fixed plan has40 train flights (two per20families, base+corrective) and20 validation flights (one per family,10base/10corrective). New geometry seeds850000–850039 and950000–950019 are disjoint from the read-only1899-seed historical/material/native-evaluation metadata union; collection independently adds the loaded actor's full ancestry and all protected evaluation/final blocks before any flight. New independent episode material seeds reuse the exact existing profile, without evaluation-palette copying. All views of a geometry retain one split group.

The new identities are `planner-current-policy-material-dagger-dataset-v1` and `planner-current-policy-material-dagger-collection-v1`. The base15-array schema is unchanged. Legacy raw `parent_checkpoint_sha256` means the behavior actor, now epoch6; explicit `behavior_checkpoint_sha256` agrees with it. `encoder_parent_checkpoint_sha256` separately remains original `4c007…`. Source snapshots include the new driver, unchanged profile/environment/base code and source files used by the actor. Production requires exact epoch6/context128/action9, source compatibility, immutable training-reference hashes, bitwise original-parent tensors and teacher-quality002.

Failed flights and invalid observations remain recorded. Invalid labels are masked; rows/history are not compacted. Actions are the actual previous executed interval, and the learned session resets for each flight. The new cache adapter must encode actual rendered RGB with the original encoder and retain these two distinct checkpoint identities.

Combining old40parent-material and new40current-material flights in the existing episode-balanced new-DAQ origin gives equal actor episode counts, approximately12.5% each under the unchanged25% origin quota. Validation uses old20+new20. This is a source composition, not a new weighting rule.

Prepare immutable plans from the complete audited reservation union:

```sh
.venv/bin/python -B -m drone_nav.current_policy_collection prepare \
  --reservations .runtime/current-policy-pilot-001/reservations.json \
  --output-dir .runtime/current-policy-pilot-001/plans
```

After reviewed source is committed and staged in a separate Studio checkout, run one training and one validation flight first. The training command is:

```sh
.venv/bin/python -B -m drone_nav.current_policy_collection collect \
  --output datasets/current-policy-pilot-001/train \
  --flight-plan .runtime/current-policy-pilot-001/plans/train-plan.json --split train \
  --reservations .runtime/current-policy-pilot-001/reservations.json \
  --actor-checkpoint /Users/generator/ai/drone-material-train/runs/studio-appearance-001/epoch-archives/studio-appearance-001.epoch-006-cb0eb134a890efe2372ce50b645f1c1d68096e962e4fc79e6612d01d8d535ff7/latest.pt \
  --actor-sha256 0de2099d27903cac40b4b94d9b2ddf6043c4e2672ae34395da4ad36e633cd382 \
  --teacher-quality-report /Users/generator/ai/drone-recovery/.runtime/recovery-round-002/teacher-quality-002.json \
  --teacher-quality-sha256 f812c7ba0d43c48966de77f1214eba7d0d342ab329056ce7cc2c52c2a010398d \
  --max-new-episodes 1 --max-wall-seconds 180
```

Use validation paths/split for its one flight. Both full-plan manifests intentionally remain `collecting`; validate with `validate_current_policy_manifest(..., require_complete=False)`. Root reviews actual15arrays, masks, causal actions, native actor, source/teacher proof, timing and no new swap. Then explicitly resume39+19 with one shared1800-second process-group watchdog across both splits, one MPS worker and no retries/automatic extension. The driver's wall budget is a between-flight stop; the runtime watchdog must enforce the hard total. Each flight remains4800tracker steps/60simseconds. Preserve partial status if the budget expires. Verify mounted NAS before mirroring.

After40current training outcomes, root separately authorized up to two train-only early-takeover **proofs**, not weighted training episodes. Select safe prefixes only from these new train scenes using the existing selector, replay their recorded commands/physics, then use the canonical teacher. The existing episode core can replay a prefix without querying a learned actor; a reset/no-predict actor can assert that. Bind exact appearance and frame/state/command replay evidence. Reject unsafe/missing prefixes explicitly; do not invent cases or use960*/970* courses. Bound these CPU proofs separately to120–240seconds after review; they do not delay the main60-flight path or silently change its counts.
