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
