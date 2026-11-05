#!/usr/bin/env python3
"""Archive completed LeViT control datasets on Studio; publication is explicit.

All old namespaces remain untouched. NAS copies are immutable and mount guarded;
HF writes require a private bucket, <=100 GB projected visible total, and full
Studio-local restore verification before the completion marker is published.
"""
from __future__ import annotations
import argparse
import importlib.util
import json
import math
from pathlib import Path
import shutil
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

def module(name, filename):
    spec = importlib.util.spec_from_file_location(name, Path(__file__).with_name(filename))
    value = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(value)
    return value

base = module('_levit_backup_base', 'backup-dataset-hf.py')
dag = module('_levit_backup_restore', 'backup-dagger-dataset.py')
SUITE = 'levit-attitude-v1'
MAX_BYTES = 100_000_000_000

def require(condition, message):
    if not condition:
        raise ValueError(message)

def inspect(train, validation):
    from drone_nav.attitude_collection import inspect_completed_dataset
    splits = {}
    seeds = {}
    for split, path in [('train', train), ('validation', validation)]:
        root, marker = base.manifest_location(path)
        manifest = inspect_completed_dataset(marker)
        if manifest is None:
            manifest = base.read_object(marker)
        require(manifest['status'] == 'complete' and manifest['split'] == split, 'Only completed matching splits may be archived')
        metadata = [base.source_record(root, 'manifest.json')]
        for name, digest in manifest.get('source_hashes', {}).items():
            metadata.append(base.source_record(root, 'source-snapshot/'+name, digest))
        files = list(metadata)
        episodes = []
        seeds[split] = set()
        for episode in manifest['episodes']:
            directory = episode['directory']
            record = base.source_record(root, directory+'/episode.json')
            require(base.read_object(record['_source']) == episode, 'Episode record differs from completed manifest')
            members = [record]
            require(set(episode['files']) == {'arrays.npz'}, 'Unexpected control dataset payload files')
            for name, entry in episode['files'].items():
                row = base.source_record(root, directory+'/'+name, entry['sha256'])
                require(row['bytes'] == entry['bytes'], 'Source payload size differs')
                members.append(row)
            episodes.append({'directory': directory, 'files': members})
            files.extend(members)
            require(episode['seed'] not in seeds[split], 'Duplicate scene seed')
            seeds[split].add(episode['seed'])
        splits[split] = {'root': root, 'manifest': manifest, 'files': files, 'metadata': metadata, 'episodes': episodes}
    require(not seeds['train'] & seeds['validation'], 'Train/validation scene seeds overlap')
    require(splits['train']['manifest']['dataset_contract'] == splits['validation']['manifest']['dataset_contract'], 'Split contracts differ')
    return splits


def prepare(splits, staging, budget):
    staging = staging.expanduser()
    require(not staging.is_symlink(), 'Symlinked staging root forbidden')
    staging = staging.resolve()
    for split in splits.values():
        require(not staging.is_relative_to(split['root']) and not split['root'].is_relative_to(staging), 'Staging must be separate from sources')
    staging.mkdir(parents=True, exist_ok=True)
    identity = {'schema': 'levit-attitude-archives-v1', 'suite': SUITE, 'splits': {
        name: {'manifest_sha256': base.digest(split['root']/'manifest.json'), 'episodes': len(split['episodes'])}
        for name, split in splits.items()}}
    plan = staging/'dataset-plan.json'
    if plan.exists():
        require(not plan.is_symlink() and base.read_object(plan) == identity, 'Staging identity differs')
    else:
        require(not any(staging.iterdir()), 'Use empty staging for a new version')
        base.atomic_json(plan, identity)
    payloads = []
    for name, split in splits.items():
        for source in split['metadata']:
            target = staging/name/source['path']
            target.parent.mkdir(parents=True, exist_ok=True)
            require(not target.is_symlink() and not any(p.is_symlink() for p in target.parents if p.is_relative_to(staging)), 'Symlinked staging forbidden')
            if not target.exists():
                shutil.copyfile(source['_source'], target)
            require(base.digest(target) == source['sha256'], 'Staged metadata differs')
            payloads.append({'path': name+'/'+source['path'], 'bytes': target.stat().st_size, 'sha256': source['sha256']})
        for episode in split['episodes']:
            archive = staging/'archives'/name/(episode['directory']+'.tar.gz')
            archive.parent.mkdir(parents=True, exist_ok=True)
            require(not archive.is_symlink() and not any(p.is_symlink() for p in archive.parents if p.is_relative_to(staging)), 'Symlinked staging forbidden')
            receipt = archive.with_suffix('.receipt.json')
            members = [dag.public(row) for row in episode['files']]
            if archive.exists():
                require(receipt.is_file() and not receipt.is_symlink(), 'Existing archive lacks receipt')
                row = base.read_object(receipt)
                require(row['source_files'] == members, 'Archive source identity differs')
            else:
                base.write_archive(archive, name, episode)
                row = {'path': str(archive.relative_to(staging)), 'bytes': archive.stat().st_size,
                       'sha256': base.digest(archive), 'source_files': members}
                base.atomic_json(receipt, row)
            base.verify_episode_archive(archive, row)
            payloads.append(row)
            require(sum(p['bytes'] for p in payloads) <= budget, 'Archive budget exceeded; completion withheld')
            print(json.dumps({'prepared_episode': episode['directory'], 'split': name, 'bytes': row['bytes']}), flush=True)
    for split in splits.values():
        for row in split['files']:
            require(base.signature(row['_source']) == row['_signature'] and base.digest(row['_source']) == row['sha256'], 'Source changed during preparation')
    manifest = {**identity, 'status': 'complete', 'files': sorted(payloads,key=lambda row:row['path']),
                'source_bytes': sum(row['bytes'] for split in splits.values() for row in split['files']),
                'upload_bytes': sum(row['bytes'] for row in payloads), 'archive_format': 'deterministic-tar-gzip-v1'}
    encoded = base.encoded(manifest)
    require(manifest['upload_bytes']+len(encoded) <= budget, 'Archive budget exceeded')
    marker = staging/'backup-manifest.json'
    require(not marker.is_symlink(), 'Symlinked completion marker forbidden')
    if marker.exists():
        require(marker.read_bytes() == encoded, 'Immutable completion differs')
    else:
        marker.write_bytes(encoded)
    return 'datasets/'+SUITE+'/'+base.digest(marker), manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--train-data', type=Path, required=True)
    parser.add_argument('--val-data', type=Path, required=True)
    parser.add_argument('--staging-dir', type=Path)
    parser.add_argument('--prepare', action='store_true')
    parser.add_argument('--publish-nas', action='store_true')
    parser.add_argument('--nas-root', type=Path)
    parser.add_argument('--nas-mib-per-second', type=float, default=64, help='Bound each NAS write/read pass to 1..128 MiB/s')
    parser.add_argument('--upload', action='store_true')
    parser.add_argument('--hf-batch-size', type=int, default=8, help='Bound HF object batches to 1..16')
    parser.add_argument('--max-archive-bytes', type=int, default=20*1024**3)
    parser.add_argument('--max-private-bytes', type=int, default=MAX_BYTES)
    args = parser.parse_args()
    if (args.prepare or args.publish_nas or args.upload) and args.staging_dir is None:
        parser.error('Explicit publication/preparation requires Studio staging directory')
    if args.publish_nas and args.nas_root is None:
        parser.error('NAS publication requires existing mounted NAS root')
    if not 0 < args.max_archive_bytes <= MAX_BYTES or not 0 < args.max_private_bytes <= MAX_BYTES:
        parser.error('Budgets must be positive and at most 100 GB')
    if not math.isfinite(args.nas_mib_per_second) or not 1 <= args.nas_mib_per_second <= 128:
        parser.error('NAS pacing must be 1..128 MiB/s')
    if not 1 <= args.hf_batch_size <= 16:
        parser.error('HF batch size must be 1..16')
    base.NAS_MIB_PER_SECOND = args.nas_mib_per_second
    try:
        splits = inspect(args.train_data, args.val_data)
        result = {'action': 'validated', 'episodes': {name:len(split['episodes']) for name,split in splits.items()}}
        if args.prepare or args.publish_nas or args.upload:
            prefix, manifest = prepare(splits,args.staging_dir,args.max_archive_bytes)
            result.update(action='prepared',prefix=prefix,archive_bytes=manifest['upload_bytes'])
            if args.publish_nas:
                result['nas'] = base.publish_nas(args.staging_dir,args.nas_root,prefix,manifest)
            if args.upload:
                from huggingface_hub import HfApi
                result['bucket'] = dag.upload(HfApi(),base.DEFAULT_BUCKET,prefix,manifest,args.staging_dir,max_private_bytes=args.max_private_bytes,batch_size=args.hf_batch_size)
        print(json.dumps(result,sort_keys=True),flush=True)
    except Exception as error:
        if isinstance(error, ValueError):
            parser.error(str(error))
        parser.exit(1,'Backup failed; check completed sources, mount, space, cached auth and private bucket. Credentials withheld.\n')

if __name__ == '__main__':
    main()
