"""Assemble disjoint goal-hold replay shards into one verified immutable split."""
from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

from .attitude_collection import atomic_json, file_hash
from .catalog_collection import SPLITS, load_catalog, plan_record
from .catalog_replay import coverage
from .hold_replay import REPLAY_VERSION, SCHEMA, _artifact_hashes

_MUTABLE_FIELDS = {'episodes', 'failures', 'status', 'coverage'}
_FILES = ('data.npz', 'qa.npz')


def _read_shards(shards, catalog_sha, split, plan):
    planned = {r['route_id']: r for r in plan}
    config = None
    receipts = []
    records = {}
    sources = {}
    for path in shards:
        blob = path.read_bytes()
        manifest = json.loads(blob)
        if (manifest.get('schema') != SCHEMA or manifest.get('replay_version') != REPLAY_VERSION
                or manifest.get('pacing_profile') != 'monotonic-bounded-wait-v1'
                or manifest.get('replay_realtime') is not True or manifest.get('physics_only') is not False
                or manifest.get('capture_only') is not False or manifest.get('status') not in ('collecting', 'complete')
                or manifest.get('catalog_sha256') != catalog_sha or manifest.get('split') != split
                or manifest.get('plan') != plan or manifest.get('failures')
                or manifest.get('coverage') != coverage(manifest['episodes'])):
            raise ValueError(f'Invalid held replay shard manifest: {path}')
        identity = {k: v for k, v in manifest.items() if k not in _MUTABLE_FIELDS}
        if config is not None and config != identity:
            raise ValueError(f'Held replay shard configuration differs: {path}')
        config = identity
        shard = path.parent
        receipts.append({'name': shard.name, 'manifest_sha256': hashlib.sha256(blob).hexdigest()})
        for row in manifest['episodes']:
            route_id = row['route_id']
            expected = planned.get(route_id)
            if (route_id in records or expected is None
                    or any(row.get(key) != value for key, value in expected.items())
                    or row.get('physics_qualified') is not True
                    or row.get('goal_hold_steps') != config['goal_hold']['consecutive_controls']):
                raise ValueError(f'Duplicate, unplanned or unqualified held replay: {route_id}')
            _artifact_hashes(shard, row)
            records[route_id] = row
            sources[route_id] = shard
    missing = planned.keys() - records.keys()
    if missing:
        raise ValueError(f'Incomplete shard union: {len(missing)} of {len(plan)} routes missing')
    return config, receipts, [records[route_id] for route_id in planned], sources


def _verify_links(shard, output, row):
    route_id = row['route_id']
    for filename in _FILES:
        source = shard / route_id / filename
        target = output / route_id / filename
        if not source.is_file() or source.is_symlink() or not target.is_file() or target.is_symlink():
            raise ValueError(f'Missing or non-regular held replay artifact: {route_id}/{filename}')
        if not os.path.samefile(source, target):
            raise ValueError(f'Canonical artifact does not link to its verified shard: {route_id}/{filename}')


def assemble(catalog, output, split, shards):
    catalog_sha, routes = load_catalog(catalog)
    plan = [plan_record(route) for route in routes if route['split'] == split]
    output = Path(output).resolve()
    shards = sorted(Path(path).resolve() for path in shards)
    if (not plan or not shards or len(set(shards)) != len(shards)
            or len({path.parent.name for path in shards}) != len(shards)
            or any(path.parent == output or path.name != 'manifest.json' for path in shards)):
        raise ValueError('Provide distinct shard manifests and a separate canonical output')
    if output.is_relative_to(Path('/Volumes')):
        from .training import mounted_nas

        ancestor = output
        while not ancestor.exists():
            ancestor = ancestor.parent
        mounted_nas(ancestor)
    config, receipts, records, sources = _read_shards(shards, catalog_sha, split, plan)
    combined = {**config, 'status': 'complete', 'episodes': records, 'failures': [],
                'coverage': coverage(records), 'assembly_shards': receipts,
                'assembly_source_sha256': file_hash(Path(__file__))}
    for path, receipt in zip(shards, receipts):
        if file_hash(path) != receipt['manifest_sha256']:
            raise ValueError(f'Shard manifest changed during assembly: {path}')

    output.mkdir(parents=True, exist_ok=True)
    destination = output / 'manifest.json'
    with (output / '.hold-assembly.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if destination.exists() and json.loads(destination.read_text()) != combined:
            raise ValueError('Existing canonical held replay manifest differs')
        for row in records:
            route_id = row['route_id']
            shard = sources[route_id]
            target = output / route_id
            if target.is_symlink():
                raise ValueError(f'Canonical route is a symlink: {route_id}')
            if not target.exists():
                if destination.exists():
                    raise ValueError(f'Published canonical route is missing: {route_id}')
                with TemporaryDirectory(prefix='.hold-assemble-', dir=output) as temp:
                    staged = Path(temp) / route_id
                    staged.mkdir()
                    for filename in _FILES:
                        source = shard / route_id / filename
                        if source.is_symlink():
                            raise ValueError(f'Shard route artifact is a symlink: {route_id}/{filename}')
                        os.link(source, staged / filename)
                    _artifact_hashes(Path(temp), row)
                    staged.rename(target)
            else:
                _artifact_hashes(output, row)
            _verify_links(shard, output, row)
        if not destination.exists():
            atomic_json(destination, combined)
    return combined


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--catalog', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--split', choices=SPLITS, required=True)
    parser.add_argument('--shard', dest='shards', type=Path, action='append', required=True)
    manifest = assemble(**vars(parser.parse_args()))
    print(json.dumps({'status': manifest['status'], 'episodes': len(manifest['episodes']),
                      'coverage': manifest['coverage']}))


if __name__ == '__main__':
    main()
