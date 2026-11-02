# Storage layout

## Current workflow

| Location | Purpose |
| --- | --- |
| GitHub `araysuter/Autopoilt-Drone` | Source code, pinned dependencies, tests, launch scripts, documentation |
| Studio `~/ai/drone-model/runs/<run-id>` | Active checkpoints, metrics, evaluation reports and recorded datasets |
| NAS `/Volumes/ML_Checkpoints/drone-model/<run-id>` | Regular checkpoint copies and selected replay artifacts |
| Optional private Hugging Face bucket | Off-site backup of selected checkpoints, manifests and evaluation reports |

GitHub does not contain model binaries, datasets, credentials or run artifacts. The Studio dashboard reads run files directly; it is not the source of truth for weights.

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
