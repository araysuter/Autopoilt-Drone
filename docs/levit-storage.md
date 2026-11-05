# LeViT control dataset storage

Run these commands **on the Mac Studio** in `~/ai/drone-model`, after both collector manifests are complete. Cached Hugging Face authentication is used by `.venv-backup`; never copy credentials into commands or logs. Simulator collection and all archive/restore bytes stay on Studio/NAS/HF.

```sh
.venv/bin/python scripts/backup-levit-dataset.py --train-data data/levit-attitude-v1-train --val-data data/levit-attitude-v1-validation
```

Substitute the actual immutable collection directories if different. The validation step requires the new collector validator; old waypoint datasets are incompatible.

```sh
.venv/bin/python scripts/backup-levit-dataset.py --train-data data/levit-attitude-v1-train --val-data data/levit-attitude-v1-validation --staging-dir artifacts/levit-attitude-v1-archive --prepare --publish-nas --nas-root /Volumes/ML_Checkpoints/drone-model
```

The NAS root must already exist under a real mounted volume. Publication copies complete lossless archives under `datasets/levit-attitude-v1/<backup-manifest-sha256>` without overwriting earlier versions. NAS copies use the default 64 MiB/s pacing (bounded by `--nas-mib-per-second` to 1..128 MiB/s) and SHA256 verification. Local staging and original datasets remain intact.

Both existing Studio environments use Python 3.10.22. The following verified environment overlay supplies the cached backup SDK (`huggingface_hub==1.12.1`) to the simulator environment without installing packages or changing authentication:

```sh
PYTHONPATH="$PWD/.venv-backup/lib/python3.10/site-packages" .venv/bin/python scripts/backup-levit-dataset.py --train-data data/levit-attitude-v1-train --val-data data/levit-attitude-v1-validation --staging-dir artifacts/levit-attitude-v1-archive --upload
```

HF uploads are bounded to eight objects per batch by default (`--hf-batch-size` accepts 1..16); every payload is downloaded directly back to Studio scratch and checked by SHA256, including every archive member. Only then is the completion manifest written to the existing private `araysuter/Autopoilt-Drone` bucket. No incomplete source datasets are published. The default new archive ceiling is 20 GiB. The entire visible bucket, including old setup objects, must remain at or below 100,000,000,000 bytes. Other unrelated private HF repository usage is outside this bucket accounting.

Verified inventory on 2026-11-05: bucket private; 3,489 objects totaling 25,138,022,684 bytes, leaving 74,861,977,316 visible bytes. Studio root had 92 GiB free. `/Volumes/ML_Checkpoints` was an SMB mount with 2.4 TiB free. Recheck these before publication; collection may have changed them. Existing namespaces (`diverse20-v1`, `planner-dagger-v1`, current-policy/material pilots and old run backups) are retained. This workflow never deletes them.
