# Storage layout

## Restore the current simulator experiment

Restore the staged dataset using the versioned restore script in the private dataset repository. It checks the hashes of the approved recordings, correction flights, GPS observations, dense maps and selected parent checkpoint. The private model repository holds the checkpoint and its route evidence. A new dataset or model version requires a separate publication. [Dataset restore instructions](https://huggingface.co/datasets/araysuter/Drone-Approved363-VisualSLAM/blob/f8e3a8ce64524b0f2321df0c39d5313c84d6dfc7/datasets/unified150-dense19-v1/README.md) · [Model revision](https://huggingface.co/araysuter/Drone-Recovery96-LeViT256/tree/6c78aa9c486c9056ce2684d5b69e07c083c86796)

The simulator code and launcher live in GitHub. The dataset version pins the matching source commit. The Studio keeps the active run directory, including intermediate checkpoints and flight traces. Verify NAS coverage per version using the corresponding archive receipt.

## Earlier baseline storage workflow

| Location | Purpose |
| --- | --- |
| GitHub `araysuter/Autopoilt-Drone` | Source code, pinned dependencies, tests, launch scripts, documentation |
| Studio `~/ai/drone-model/runs/<run-id>` | Active checkpoints, metrics, evaluation reports and recorded datasets |
| NAS `/Volumes/ML_Checkpoints/drone-model` | Full versioned archive of datasets, runs, checkpoints, replays, source provenance and reports |
| Private Hugging Face bucket `araysuter/Autopoilt-Drone` | Compact canonical dataset iterations, selected checkpoints and their verification records |

GitHub does not contain model binaries, datasets, credentials or run artifacts. The Studio dashboard reads run files directly; it is not the source of truth for weights.

## Retention policy clarified on 2026-11-03

The NAS has the full user-configured **2.5 TB** available to this project. Keep
well-named versions and their records; do not delete archived experiments or
datasets merely to satisfy the earlier 100 GB experiment allowance. Use unique
run IDs, content-addressed dataset versions, and immutable checkpoint records.
Mutable `latest` pointers are conveniences, not a replacement for the archive.
Verify the actual mounted volume before writing; never create a local substitute
for a missing NAS mount.

The **100 GB ceiling applies to Hugging Face**, where uploads should be selective:
one canonical copy per published iteration, selected evaluated checkpoints, and
small manifests/proofs. Keep intermediate checkpoints, duplicate payloads,
derived feature caches and detailed experiment history on the NAS. A new
training view over an existing raw release should reference that release and
publish only its small view descriptor and provenance, rather than uploading
the raw dataset again. Preserve existing published releases unless a deliberate
retention change is authorized; do not enable automatic delete-mirroring.

The earlier recovery-round combined 100 GB accounting is retained as historical
evidence, not a new NAS quota. Storage retention does not change RAM/swap guards
or bounded training-run limits. Studio files remain the active working copies;
the NAS is the long-term archive.

On 2026-11-03, raw DAgger release
`b72dcde0ad69f8c812783ce5388de2bfe81c701c1afb8366e91d3c3e0981da68`
was verified on both NAS and private HF: 399 objects totaling 2,537,604,308 bytes
per destination. Every payload and archive member passed restoration checks.
Verified private HF usage after that release was 14,248,455,400 bytes; recheck
current account usage before each subsequent upload.

## Private Hugging Face backup

Hugging Face Storage Buckets are mutable, non-versioned object storage suitable for checkpoints and intermediates. The user created `araysuter/Autopoilt-Drone`; its privacy and cached Studio account were verified on 2026-11-02. It is not required to run training. Uploads are opt-in and no paid plan is enabled.

Use immutable object paths such as `runs/<run-id>/checkpoints/<step>-<sha256>.pt` plus a manifest containing the source Git commit, configuration, simulator revision, seeds, dataset hashes and evaluation results. Never treat an overwritten `latest.pt` object as permanent version history. Copy only finalized local checkpoints; keep training independent of internet availability. Start with best/final checkpoints and reports rather than every epoch or all raw camera footage. Verify uploaded sizes/checksums and a restore before deleting any source copy. Do not enable delete-mirroring by default.

The free account's documented private allowance is 100 GB across Hub storage types, not an additional allowance per bucket. Check actual account usage and permissions before upload. Do not enable paid storage without the user's instruction. Authenticate locally with a scoped credential; never put a token in Git, logs or chat. Completed model/dataset releases can later use versioned model/dataset repositories with cards.

References checked 2026-11-02:
- https://huggingface.co/docs/hub/storage-buckets
- https://huggingface.co/docs/hub/storage-limits

## Commands (run directly on the Studio)

The backup helper only uploads completed experiment runs and their selected evaluated best checkpoint plus allowlisted metadata. Raw camera data, environment files and unrelated files are excluded. A dry-run stages and checks files locally without network access:

```bash
.venv/bin/python scripts/backup-hf.py --run-dir runs/studio-imitation-001
```

For upload, use an isolated optional environment (dependencies download directly on the Studio):

```bash
.venv/bin/python -m venv .venv-backup
.venv-backup/bin/python -m pip install -r requirements-backup.txt
# Only if the Studio is not already logged in:
.venv-backup/bin/hf auth login
.venv-backup/bin/python scripts/backup-hf.py --run-dir runs/studio-imitation-001 --upload
```

The tool requires the existing destination to be private, refuses an occupied content-hash prefix, stages stable copies, checks uploaded file sizes and publishes `backup-manifest.json` last. An interrupted partial upload has no completion manifest and is not a verified backup; do not erase source copies. Remote size checks are not an end-to-end checksum restore test. Restore into a separate directory and compare every SHA-256 in the manifest before using weights. Avoid concurrent uploads to the same run prefix because the provider does not guarantee atomic create-if-absent.

## Verified first backup

On 2026-11-02, the completed `studio-imitation-001` selected checkpoint and eight metadata/report files were uploaded directly from the Studio to the private bucket. The nine payload files total 1,068,810 bytes, plus the completion manifest. All nine were downloaded into a temporary Studio directory and their SHA-256 values and sizes matched; the manifest hash matched its content-addressed prefix. Original Studio and NAS copies were retained. This verified backup is an explicit upload, not an automatic schedule.

Prefix: `runs/studio-imitation-001/f9b0ecbdc18a8f01a02c8e91bdd69bb297d03cfd4dec1ff2e69b1ed23ff057a7`.
