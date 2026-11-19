#!/usr/bin/env python3
"""Verify disjoint collection shards and assemble a canonical split manifest."""
import argparse
import hashlib
import json
import os
from pathlib import Path


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--split-root', type=Path, required=True)
    p.add_argument('shards', nargs='+', type=Path)
    args = p.parse_args()
    root = args.split_root.resolve()
    root.mkdir(parents=True, exist_ok=True)
    target = root / 'manifest.json'
    manifests = [json.loads((s / 'manifest.json').read_text()) for s in args.shards]
    varying = {'status', 'episodes', 'failures'}
    config = {k: v for k, v in manifests[0].items() if k not in varying}
    if any({k: v for k, v in m.items() if k not in varying} != config for m in manifests):
        raise ValueError('Shard plan or configuration differs')
    plan = [r['route_id'] for r in config['plan']]
    if len(set(plan)) != len(plan):
        raise ValueError('Duplicate route in plan')
    found, episodes, failures = {}, [], []
    for shard, manifest in zip(args.shards, manifests):
        for group, result in (('episodes', episodes), ('failures', failures)):
            for record in manifest[group]:
                route = record['route_id']
                if route in found or route not in plan:
                    raise ValueError(f'Duplicate or unplanned route: {route}')
                found[route] = record
                if 'directory' in record:
                    if record['directory'] != route or Path(route).name != route:
                        raise ValueError(f'Unsafe route directory: {route}')
                    src = shard / route
                    for filename, key in (('qa.npz', 'qa_sha256'), ('data.npz', 'sha256')):
                        if key in record and digest(src / filename) != record[key]:
                            raise ValueError(f'Bad {filename} checksum: {route}')
                    if group == 'episodes' and not {'qa_sha256', 'sha256'} <= record.keys():
                        raise ValueError(f'Missing episode checksums: {route}')
                result.append(record)
    if set(found) != set(plan):
        raise ValueError(f'Incomplete union: {len(set(plan)-set(found))} routes missing')
    for shard, manifest in zip(args.shards, manifests):
        for record in manifest['episodes'] + manifest['failures']:
            if 'directory' not in record:
                continue
            route = record['route_id']
            dest = root / route
            dest.mkdir(exist_ok=True)
            for filename, key in (('qa.npz', 'qa_sha256'), ('data.npz', 'sha256')):
                if key in record:
                    source, link = shard / route / filename, dest / filename
                    if link.exists():
                        if not os.path.samefile(source, link) or digest(link) != record[key]:
                            raise ValueError(f'Conflicting existing link: {link}')
                    else:
                        os.link(source, link)
    combined = {**config, 'status': 'complete', 'episodes': episodes, 'failures': failures,
                'assembly_shards': [{'name': s.name, 'manifest_sha256': digest(s / 'manifest.json')}
                                    for s in args.shards]}
    if target.exists():
        if json.loads(target.read_text()) != combined:
            raise ValueError('Existing canonical manifest differs')
        print(json.dumps({'planned': len(plan), 'episodes': len(episodes), 'failures': len(failures)}))
        return
    temp = root / '.manifest.assembly.tmp'
    temp.write_text(json.dumps(combined, indent=2) + '\n')
    os.replace(temp, target)
    print(json.dumps({'planned': len(plan), 'episodes': len(episodes), 'failures': len(failures)}))


if __name__ == '__main__':
    main()
