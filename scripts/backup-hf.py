#!/usr/bin/env python3
"""Opt-in, selected-artifact backup to an existing private Hugging Face bucket.

Dry-run is local only. Install requirements-backup.txt and authenticate using
`hf auth login` before passing --upload. This tool never creates a bucket,
changes visibility, deletes remote files, or enables paid storage.
API reference: https://huggingface.co/docs/huggingface_hub/guides/buckets
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import shutil
import tempfile
from pathlib import Path

DEFAULT_BUCKET = 'araysuter/Autopoilt-Drone'
METADATA = ('experiment.json', 'selection.json', 'evaluation.json',
            'warm-development.json', 'final-development.json',
            'config.json', 'manifest.json', 'metrics.jsonl')
STAGE_METADATA = ('config.json', 'manifest.json', 'metrics.jsonl')
PLANNER_CONTRACT = 'mobilenetv3large224-state13-world-waypoints3-v1'


def allowed_file(root, name):
    path = root / name
    resolved = path.resolve(strict=True)
    if not resolved.is_relative_to(root) or not resolved.is_file() or path.is_symlink():
        raise ValueError('Backup source must be a regular file inside the run')
    # Reject symlinked stage directories as well.
    if any(parent.is_symlink() for parent in path.parents if parent != root and parent.is_relative_to(root)):
        raise ValueError('Symlinked backup directories are not allowed')
    return resolved


def read_json(root, name):
    value = json.loads(allowed_file(root, name).read_text())
    if not isinstance(value, dict):
        raise ValueError('Expected run metadata object')
    return value


def completed(root):
    experiment = read_json(root, 'experiment.json')
    if experiment.get('status') != 'complete':
        raise ValueError('Only completed experiment runs can be backed up')
    return experiment


def checkpoint_name(root, recorded):
    """Normalize only the two legacy stages or a selected run-root planner file."""
    if not isinstance(recorded, str):
        raise ValueError('Completed run must identify its evaluated checkpoint')
    path = Path(recorded)
    if path.parts[-2:] in (('warm', 'best.pt'), ('final', 'best.pt')):
        return '/'.join(path.parts[-2:])
    if path.name in ('best.pt', 'latest.pt') and (
            path.parts == (path.name,) or path.is_absolute() and path.parent.name == root.name):
        return path.name
    raise ValueError('Only selected warm/best.pt, final/best.pt, or run-root planner best.pt/latest.pt may be backed up')


def planner_metadata(root, experiment, evaluation):
    """Validate JSON provenance without importing torch or unpickling weights."""
    if experiment.get('model_contract') != PLANNER_CONTRACT or evaluation.get('model_contract') != PLANNER_CONTRACT:
        raise ValueError('Run-root checkpoints require matching planner model contracts')
    if evaluation.get('status') != 'complete' or evaluation.get('evaluation_kind') != 'simulator_learned_policy_replay':
        raise ValueError('Run-root planner checkpoint requires a complete learned-policy evaluation')
    expected = evaluation.get('checkpoint_sha256')
    if not isinstance(expected, str) or not re.fullmatch(r'[0-9a-f]{64}', expected):
        raise ValueError('Run-root planner evaluation must declare checkpoint_sha256')
    # These root files are necessary to explain and resume the selected new trainer.
    read_json(root, 'config.json')
    manifest = read_json(root, 'manifest.json')
    allowed_file(root, 'metrics.jsonl')
    if manifest.get('identity', {}).get('model_contract') != PLANNER_CONTRACT:
        raise ValueError('Planner training manifest model contract disagrees')
    return {'model_contract': PLANNER_CONTRACT, 'trainer_status': experiment['status'],
            'evaluation_status': evaluation['status']}


def digest(path):
    value = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            value.update(block)
    return value.hexdigest()


def prepare(root: Path, staging: Path):
    root = root.resolve(strict=True)
    experiment = completed(root)
    evaluation = read_json(root, 'evaluation.json')
    selection = read_json(root, 'selection.json') if (root / 'selection.json').exists() else {}
    selected = selection.get('selected_checkpoint') or evaluation.get('checkpoint')
    # Absolute recorded paths may refer to the original Studio location after restore.
    checkpoint = checkpoint_name(root, selected)
    reported = evaluation.get('checkpoint')
    if not isinstance(reported, str) or checkpoint_name(root, reported) != checkpoint:
        raise ValueError('Selection and held-out evaluation checkpoint disagree')
    root_planner = '/' not in checkpoint
    provenance = planner_metadata(root, experiment, evaluation) if root_planner else {}
    names = [name for name in METADATA if (root / name).exists()]
    if not root_planner:
        stage = checkpoint.split('/')[0]
        names += [f'{stage}/{name}' for name in STAGE_METADATA if (root / stage / name).exists()]
    names.append(checkpoint)
    records = []
    for name in sorted(names):
        source = allowed_file(root, name)
        before = source.stat()
        target = staging / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, target)
        sha = digest(target)
        after = source.stat()
        if (before.st_size, before.st_mtime_ns, before.st_ino) != (after.st_size, after.st_mtime_ns, after.st_ino) or digest(source) != sha:
            raise ValueError('Run files changed while staging; retry after all writers stop')
        records.append({'path': name, 'bytes': target.stat().st_size, 'sha256': sha})
    if root_planner and next(item['sha256'] for item in records if item['path'] == checkpoint) != evaluation['checkpoint_sha256']:
        raise ValueError('Selected planner checkpoint SHA-256 disagrees with held-out evaluation')
    completed(root)
    # Recheck every source once the complete staging set exists.
    for item in records:
        if digest(allowed_file(root, item['path'])) != item['sha256']:
            raise ValueError('Run changed during backup staging')
    manifest = {'schema': 1, 'run': root.name, 'selected_checkpoint': checkpoint, 'files': records, **provenance}
    encoded = json.dumps(manifest, sort_keys=True, indent=2).encode() + b'\n'
    content_hash = hashlib.sha256(encoded).hexdigest()
    run_name = re.sub(r'[^A-Za-z0-9_.-]', '_', root.name)[:100]
    prefix = f'runs/{run_name}/{content_hash}'
    (staging / 'backup-manifest.json').write_bytes(encoded)
    return prefix, manifest


def upload(api, bucket, prefix, manifest, staging):
    # No mutation before an authenticated privacy check and immutable-prefix check.
    info = api.bucket_info(bucket_id=bucket)
    if info.private is not True:
        raise ValueError('Refusing upload: destination bucket is not private')
    if next(iter(api.list_bucket_tree(bucket_id=bucket, prefix=prefix + '/', recursive=True)), None) is not None:
        raise ValueError('Immutable backup prefix already exists; refusing to overwrite')
    api.batch_bucket_files(bucket_id=bucket, add=[(staging / item['path'], prefix + '/' + item['path'])
                                                for item in manifest['files']])
    remote = {item.path: item for item in api.list_bucket_tree(bucket_id=bucket, prefix=prefix + '/', recursive=True)}
    for item in manifest['files']:
        actual = remote.get(prefix + '/' + item['path'])
        if actual is None or getattr(actual, 'size', None) != item['bytes']:
            raise ValueError('Remote file-size verification failed; backup has no completion manifest')
    # Published last: this marker means all payload sizes were verified. A restore
    # must additionally verify each SHA-256 before source copies are removed.
    api.batch_bucket_files(bucket_id=bucket, add=[(staging / 'backup-manifest.json', prefix + '/backup-manifest.json')])


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-dir', required=True, type=Path)
    parser.add_argument('--bucket', default=DEFAULT_BUCKET)
    parser.add_argument('--upload', action='store_true', help='Explicitly upload; default only stages and prints the plan')
    args = parser.parse_args(argv)
    if not re.fullmatch(r'[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+', args.bucket):
        parser.error('--bucket must be namespace/name')
    try:
        with tempfile.TemporaryDirectory(prefix='drone-backup-') as temporary:
            staging = Path(temporary)
            prefix, manifest = prepare(args.run_dir, staging)
            print(json.dumps({'bucket': args.bucket, 'prefix': prefix, 'upload': args.upload,
                              'files': manifest['files']}, indent=2))
            if args.upload:
                try:
                    from huggingface_hub import HfApi
                except ImportError:
                    raise ValueError('Install requirements-backup.txt and authenticate locally with hf auth login') from None
                upload(HfApi(), args.bucket, prefix, manifest, staging)
                print('Uploaded selected artifacts; sizes verified. Verify SHA-256 during restore before removing local copies.')
    except Exception as exc:
        # Never echo SDK exception messages: they can contain authenticated URLs.
        if isinstance(exc, ValueError):
            parser.error(str(exc))
        parser.exit(1, 'Backup failed. Check local files, cached Hugging Face authentication and bucket access; no credentials are printed.\n')


if __name__ == '__main__':
    main()
