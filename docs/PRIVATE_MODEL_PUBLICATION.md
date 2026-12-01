# Private model publication

Every future Hugging Face model update must include its matching route plot in
the model card. Show all twenty baseline development scenes: learned paths are
solid, and the teacher reference is dashed and faded. Display each policy's
success/collision/timeout outcomes truthfully, including teacher failures. Label
the teacher as a privileged expert development reference, never an autonomous
learned-policy result or evidence of real flight. These repeatedly consumed
development scenes must never become training examples.

Run `scripts/publish-private-model.py` directly on the Mac Studio. All checkpoint
bytes go from Studio to the private model repository; do not relay them through a
laptop. This helper does not train, instantiate a model, alter the learner,
construct scenes, or touch dataset/bucket/collection contents. Generate the route
plate with `scripts/plot-model-routes.py --evaluation RAW --summary SUMMARY
--teacher TEACHER --output /path/to/routes-epoch-NNN.png` and inspect the PNG before
publication. The renderer verifies scene identities, source hashes, and goals
before drawing all twenty learned/expert comparisons and emitting the manifest. Teacher reference collection may use one bounded CPU worker and the
matching simulator/expert source; it must not compete for MPS with training.

## Matching evidence

The checkpoint is named `epoch-NNN.pt`. Supply its complete raw evaluation, valid
complete evaluation summary, model card, PNG, and route manifest. The manifest
requires these fields:

```json
{
  "epoch": 5,
  "checkpoint_sha256": "<checkpoint SHA256>",
  "source_commit": "<40-character simulator/expert source revision>",
  "evaluation_sha256": "<raw evaluation SHA256>",
  "evaluation_summary_sha256": "<summary SHA256>",
  "plot_file": "routes-epoch-005.png",
  "plot_sha256": "<PNG SHA256>",
  "baseline_episode_ids": ["<the exact twenty baseline episode IDs>"],
  "learned_style": "solid",
  "teacher_reference": {
    "kind": "privileged-expert-development-reference",
    "same_scenes": true,
    "style": "dashed-faded",
    "file": "teacher-reference-epoch-005.json",
    "sha256": "<teacher JSON SHA256>"
  }
}
```

The PNG and teacher JSON must be beside the route manifest, named
`routes-epoch-NNN.png` and `teacher-reference-epoch-NNN.json` respectively so the
published manifest remains portable. The teacher JSON has
`complete: true`, `purpose: "consumed-development-plot-reference-only-never-training"`, the same
`source_commit`, and twenty `flights`. Each flight must match the raw evaluation's
`episode_id`, `seed`, `family`, `layout_id`, and `scenario`; include its actual
`status`, `teacher_used: true`, and `student_autonomous: false`. Retain source
hashes, exact scene geometry, settings, timestamped actions and trajectory traces
in this JSON so a reference can be audited. Reuse a teacher reference only when
the complete suite, settings, geometry, and source identity match. Hashes and
labels establish identity; visual review is still required to establish that the
rendered image accurately represents those traces.

Embed the relative image in the model card:

```markdown
![Learned solid paths and privileged expert dashed/faded reference](evaluation/routes-epoch-005.png)
```

Keep epoch/checkpoint, best-versus-latest selection, metrics, contract, sensors,
source lineage, load instructions, and limitations consistent throughout the
card. Weighted composite scores are not accuracy percentages. Do not invent a
license or imply untouched generalization or hardware validation.

## Validate, then upload

Use the existing Studio Hugging Face environment and cached local authentication.
Do not put tokens in commands, cards, manifests, or logs. Paths below are example
paths on Studio; keep large replaceable staging in a verified Time Machine
excluded location. Verify a real mounted NAS before any separately authorized
checkpoint mirroring; never create a local imitation of a missing mount.

```sh
python scripts/publish-private-model.py \
  --repo araysuter/Drone-Recovery96-LeViT256 \
  --checkpoint /path/to/epoch-005.pt \
  --evaluation /path/to/evaluation-005.json \
  --summary /path/to/evaluation-005.summary.json \
  --route-manifest /path/to/routes-epoch-005.manifest.json \
  --card /path/to/README.md
```

Without `--upload`, this performs local validation only, without importing Hugging
Face or using the network. Add `--upload --receipt /path/to/publication-receipt.json`
for an authorized publication. Add `--create` only when creation of a new private
model repository is intended. `--extra REMOTE=LOCAL` explicitly selects additional
JSON/Markdown files such as configuration and lineage; review these individually
for sensitive material. There is no directory upload or automatic log discovery.

The improved fresh-map arm also requires an eligible frozen development
selection and separately completed `--reserved-results /path/to/final-results.json`
for the same checkpoint. The development gate requires a Full60 index above
2.90, more full-course stopped holds, no increase in full-course or total
collisions, and a lower median full-course terminal distance against the
complete matched prior warm start. The prior reference transferred the map
encoder, while the improved learner initializes it afresh. The comparison
therefore measures the complete recipe against the reference. Among eligible
checkpoints, the highest physical rank wins. If none qualify, the highest
physical rank is recorded as ineligible. Reserve the final test for the frozen
checkpoint after all development evaluations complete.

The uploader requires `private is True` before preparing upload operations and
again immediately before commit. It uses a parent-commit guard, rechecks file
identity before sending, then verifies private status, every remote file's size
and content hash, and the checkpoint's LFS SHA256 after the commit. It skips an
identical existing checkpoint and refuses to replace a different checkpoint at
the same filename. No deletion or privacy change is performed. Earlier model
artifacts remain in the repository and its commit history. Publication can fail
after a commit if verification fails; inspect that state before retrying.

Keep the receipt outside Git with repository ID, private checks, commit, epoch,
file sizes, and hashes. A successful upload is not a new simulator evaluation;
record any inference/replay validation separately.

For distinct experiment checkpoints in the same repository, pass
`--experiment NAME`. The publisher keeps the weights, card and matching
evidence together under `experiments/NAME/` and rejects different bytes at any
existing experiment path. Use an explicit `--extra evaluation/raw.json=FILE`
to include the complete raw evaluation. A PPO endpoint should identify its
training cycle and transition count wherever the publication format uses the
epoch number. State the launch and time horizon for every flight comparison.

To index the new experiment, prepare a copy of the repository README from its
current revision, preserve its historical checkpoint description, and embed
`experiments/NAME/evaluation/routes-epoch-NNN.png`. Supply this copy with
`--index-card` and the revision with `--index-parent`. If the parent changes,
rebuild the index from the newer revision before publishing.
