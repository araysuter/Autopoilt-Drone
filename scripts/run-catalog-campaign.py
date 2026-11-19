#!/usr/bin/env python3
"""Run disjoint, bounded, resumable collection shards."""
import argparse
import concurrent.futures
import json
import os
from pathlib import Path
import subprocess
import sys
import time

root = None
source = None
catalog = None
routes = []
python = Path(sys.executable)
bridge = vocab = None


def run(job):
    split, n, selected = job
    out = root / 'collection' / split / f'shard-{n:02d}'
    out.parent.mkdir(parents=True, exist_ok=True)
    log = root / f'collection-{split}-{n:02d}.log'
    cmd = [str(python), '-u', '-m', 'drone_nav.catalog_collection', '--catalog', str(catalog),
           '--output', str(out), '--split', split, '--bridge', str(bridge), '--vocabulary', str(vocab),
           '--max-routes', str(len(selected)), '--max-wall-seconds', '3500']
    for route in selected:
        cmd.extend(['--route-id', route])
    env = {**os.environ, 'OMP_NUM_THREADS': '2'}
    with log.open('a') as stream:
        while True:
            call = cmd + (['--resume'] if out.exists() else [])
            stream.write(f'\n--- invocation {time.time()} ---\n'); stream.flush()
            code = subprocess.run(call, cwd=source, env=env, stdout=stream, stderr=subprocess.STDOUT).returncode
            if code:
                raise RuntimeError(f'{split}/{n} exited {code}; see {log}')
            manifest = json.loads((out / 'manifest.json').read_text())
            done = {r['route_id'] for r in manifest['episodes'] + manifest['failures']}
            remaining = set(selected) - done
            if not remaining:
                return {'split': split, 'shard': n, 'episodes': len(manifest['episodes']),
                        'failures': len(manifest['failures'])}
            stream.write(f'Will resume {len(remaining)} pending routes\n'); stream.flush()


def main():
    global root, source, catalog, routes, bridge, vocab
    parser = argparse.ArgumentParser()
    parser.add_argument('root', type=Path)
    root = parser.parse_args().root.resolve()
    source = root / 'production-source'
    catalog = root / 'approved-routes.json'
    routes = json.loads(catalog.read_text())['routes']
    bridge, vocab = root / 'production-bin/drone-stella-bridge', root / 'production-bin/orb_vocab.fbow'
    jobs = []
    for split, count in [('train', 4), ('validation', 1), ('development', 1)]:
        ids = [r['id'] for r in routes if r['split'] == split]
        for n in range(count):
            selected = ids[n::count]
            if selected:
                jobs.append((split, n, selected))
    with concurrent.futures.ThreadPoolExecutor(max_workers=len(jobs)) as pool:
        futures = [pool.submit(run, job) for job in jobs]
        results = [f.result() for f in futures]
    (root / 'collection-workers-complete.json').write_text(json.dumps(results, indent=2) + '\n')
    for split in ('train', 'validation', 'development'):
        split_root = root / 'collection' / split
        shards = sorted(split_root.glob('shard-*'))
        subprocess.run([str(python), str(source / 'scripts/assemble-catalog-shards.py'),
                        '--split-root', str(split_root), *map(str, shards)], check=True)
    print(json.dumps(results), flush=True)


if __name__ == '__main__':
    main()
