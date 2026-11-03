# Immutable diverse20 dataset backup

`scripts/backup-dataset-hf.py` backs up the **original complete collection**, including failed expert episodes and corrective episodes. Collection completion does not mean every simulated flight succeeded. Any filtered training view is a separate artifact; never replace these original 500 training and 100 validation episodes with that view.

The helper requires complete `diverse20-v1` manifests with the original 500/100 episode counts, training seeds 100000–100499, validation seeds 200000–200099, balanced coverage of all twenty named scene families, matching collection/renderer provenance, and disjoint splits. It checks all four NPY headers, allocated/valid row counts, payload byte counts and SHA-256 values, plus the exact committed `episode.json` records. It does not load numpy, torch, a simulator, or Hugging Face packages for local validation/preparation. Training may continue reading these committed sources; collection writers must already be finished.

Each episode becomes one deterministic, lossless `.tar.gz` archive containing the exact original four NPY files and `episode.json`. Unused allocated rows remain intact and compress efficiently. Archives stream through fixed-size buffers; the helper never copies an entire dataset into RAM or makes a second uncompressed dataset. Local preparation requires space for the compressed archives. Completed local archives have checksum receipts and are reused on a repeated command; incomplete temporary archives are never published.

The prepared backup includes both original root manifests and `collection.json` files, source Git revisions and source hashes, a dataset README with episode types/outcomes, and `backup-manifest.json`. The index records every original file's bytes/hash and every compressed archive's bytes/hash. The index's own SHA-256 determines the immutable version path:

```text
datasets/diverse20-v1/<backup-manifest-sha256>/
```

A later dataset produces a different version directory. Existing versions are preserved. Model checkpoints, code snapshots and run logs remain separate versioned backups.

## Commands on the Mac Studio

Use the actual completed collection paths. The following paths are examples. Default execution checks local sources and prints counts/storage estimates, with no archive creation or network access:

```bash
python3 scripts/backup-dataset-hf.py \
  --train-data data/diverse20-train-500 \
  --val-data data/diverse20-validation-100
```

Prepare archives in a separate local directory. Keep this directory for resumable publication:

```bash
python3 scripts/backup-dataset-hf.py \
  --train-data data/diverse20-train-500 \
  --val-data data/diverse20-validation-100 \
  --prepare --staging-dir outputs/diverse20-dataset-backup
```

Publish the same archives as an immutable NAS version. `--nas-root` must already exist below a real mounted filesystem. The helper rechecks the mount before writes, copies into a temporary version directory, verifies every copied SHA-256, writes the completion index last, then renames the whole version into place. A missing mount never becomes a local replacement directory. Existing identical versions are verified and left intact; conflicts fail.

```bash
python3 scripts/backup-dataset-hf.py \
  --train-data data/diverse20-train-500 \
  --val-data data/diverse20-validation-100 \
  --staging-dir outputs/diverse20-dataset-backup \
  --nas-root /Volumes/ML_Checkpoints/drone-model
```

Upload requires the optional existing backup environment and cached Hugging Face authentication. `--upload` uses the existing private bucket `araysuter/Autopoilt-Drone`; it does not create buckets, change privacy, remove files, or enable paid storage. Pass known private-account usage outside this bucket via `--other-private-bytes` so the allowance estimate includes it. The helper checks visible bucket bytes plus this supplied usage against at most 100,000,000,000 bytes before uploading.

```bash
.venv-backup/bin/python scripts/backup-dataset-hf.py \
  --train-data data/diverse20-train-500 \
  --val-data data/diverse20-validation-100 \
  --staging-dir outputs/diverse20-dataset-backup --upload
```

Repeat the identical command to resume an interrupted upload. Matching objects under the same content-addressed prefix are retained after a size check. Unexpected paths or conflicting sizes fail; no existing object is overwritten. Upload requests group up to sixteen payloads, followed by a paginated prefix listing that checks every uploaded object; resume still works for individual archives. The completion index is uploaded only after every expected payload exists with the expected size. These checks establish remote sizes; they do not replace SHA-256 restore verification.

## Restore verification

Download `backup-manifest.json` directly on the Studio and confirm its SHA-256 equals the version directory name. Download at least one episode archive into a new temporary Studio directory and check its SHA-256 and size against that index. The helper's stdlib function `verify_episode_archive(downloaded_archive, archive_record)` also streams the decompressed member bytes and verifies every original NPY/JSON checksum without loading the images into RAM.

For a full restore, download all listed files, verify their archive hashes, inspect each tar member against `source_files`, and extract only the listed regular relative paths into a new empty directory. Archive members begin with `train/` or `validation/`; extracting all archives reconstructs the original relative paths beside the preserved manifests. Verify all restored source-file hashes and valid row counts before training from a restored dataset or deleting any source. Keep original Studio and NAS copies until the required restore checks pass.

## Corrective collection-v3 versions

The same helper also accepts explicit `planner-collection-v3` flight plans with `--train-episodes 400 --val-episodes 80`. Counts remain explicit: the default stays the original 500/100 collection. The helper verifies the exact ordered flight plan rather than assuming contiguous seeds or equal family counts. Fresh training and validation seeds use 400000–499999 and 500000–599999; explicitly promoted retired test failures require their recorded evaluation SHA-256 and training-only corrective flag. These retired seeds are no longer held out.

Every committed episode remains in the backup, including failures and rows with no valid expert label. The six original arrays are stored byte for byte: frames, states, targets, timestamps, `expert_valid` (bool), and `expert_status` (uint8). The helper checks the masks against status codes/validity mappings and episode/manifest totals. Both split `flight-plan.json` files, collection configs, manifests, and per-episode plans/status/outcomes remain preserved. All source hashes and Git revisions remain in their original provenance; code snapshots and checkpoint backups are separate artifacts.

Pass `--lineage outputs/<run>/dataset-lineage.json` containing this shape, with the **actual verified original row counts** and exact retired seed list from the new training plan:

```json
{
  "schema": "planner-dataset-lineage-v1",
  "parent_dataset": {
    "bucket": "araysuter/Autopoilt-Drone",
    "prefix": "datasets/diverse20-v1/e8876af4739d35c73cc630374b66f13f1bbcf226b96a7470031e33a6d5d534d8",
    "manifest_sha256": "e8876af4739d35c73cc630374b66f13f1bbcf226b96a7470031e33a6d5d534d8",
    "splits": {
      "train": {"episodes": 500, "rows": 1},
      "validation": {"episodes": 100, "rows": 1}
    }
  },
  "parent_checkpoint_sha256": "4c00761799d5dd8f5bad4cea8f8906fadb604232a90e2ddd490b63aa77f6aefd",
  "retired_test_seeds": []
}
```

The `rows: 1` values and empty retired list above are placeholders, not a runnable provenance file. Build the actual file from the verified parent's `backup-manifest.json` (`splits.<split>.rows`) and the new training collection's `flight_plan.provenance.retired_test_seeds`. Reverify the selected checkpoint hash before collection. Validation may record a null corrective checkpoint because it uses only expert behavior; the lineage still records the frozen training parent.

The new immutable `backup-manifest.json` links that parent version and checkpoint. `multi-source-plan.json` catalogs both sources and aggregate episode/observed-row totals. Parent archives are referenced, never read wholesale or copied into the new version. The private-bucket publisher requires the referenced parent completion marker to exist, preserves every existing prefix, checks the 100 GB allowance estimate, and uploads only the new payloads.

Run preparation and NAS/private-bucket publication **before starting the main training stage**. NAS copy and readback checks default to 8 MiB/s per sequential pass (`--nas-mib-per-second 8`), with one full checksum readback per newly copied payload. Interrupted publication keeps a hidden partial version and reuses checksum-verified files on retry; only the final atomic directory rename makes it a complete version. No bulk old-version rehash is needed to create a new corrective version. Use local staging on the Studio, lower process priority, and keep all main training/checkpoint mirroring paused until backup completes.

```bash
nice -n 10 .venv-backup/bin/python scripts/backup-dataset-hf.py \
  --train-data data/<new-training-source> \
  --val-data data/<new-validation-source> \
  --train-episodes 400 --val-episodes 80 \
  --lineage outputs/<run>/dataset-lineage.json \
  --staging-dir outputs/<run>/dataset-backup \
  --nas-root /Volumes/ML_Checkpoints/drone-model \
  --nas-mib-per-second 8 --upload
```

For a multi-source restore, first verify each version directory name against its own completion manifest SHA-256. Restore the original prefix and corrective prefix into **separate new directories**, verify their archives and individual source hashes, and point the multi-source training plan at both manifests. Never merge split manifests or replace the original 500/100 source directories. Before starting training, download at least one newly uploaded episode archive and run `verify_episode_archive`; remote size verification alone is insufficient. Record that restore result next to the immutable dataset version and selected checkpoint hash.
