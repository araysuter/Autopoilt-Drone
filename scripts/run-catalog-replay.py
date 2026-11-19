#!/usr/bin/env python3
"""Replay completed raw captures as they arrive, one worker per split."""
import argparse
import concurrent.futures
import json
import os
from pathlib import Path
import subprocess
import sys
import time


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('root', type=Path)
    root = parser.parse_args().root.resolve()
    source = root / 'replay-source'

    def run(split):
        target = root / 'collection' / split
        log = root / f'replay-{split}.log'
        with log.open('a') as stream:
            while True:
                sources = sorted((root / 'collection' / split).glob('shard-*/manifest.json'))
                sources += sorted((root / 'capture-v2' / split).glob('shard-*/manifest.json'))
                sources += sorted((root / 'capture-repair' / split).glob('*/manifest.json'))
                sources += sorted((root / 'capture-v3-repairs' / split).glob('*/manifest.json'))
                if not sources:
                    time.sleep(15)
                    continue
                failures = []
                repaired = set()
                for path in sources:
                    data = json.loads(path.read_text())
                    for row in data['episodes'] + data['failures']:
                        if row.get('sha256') and row.get('physics_qualified', True):
                            repaired.add(row['route_id'])
                        elif row.get('physics_qualified') is False:
                            failures.append({'route_id': row['route_id'], 'reason': row.get('reason'),
                                             'source': str(path.relative_to(root))})
                report = [row for row in failures if row['route_id'] not in repaired]
                status = root / f'physical-failures-{split}.json'
                temporary = status.with_suffix('.tmp')
                temporary.write_text(json.dumps(report, indent=2) + '\n')
                os.replace(temporary, status)
                manifest_path = target / 'manifest.json'
                if manifest_path.exists():
                    current = json.loads(manifest_path.read_text())
                    if current['status'] == 'complete':
                        return {'split': split, 'episodes': len(current['episodes']), 'coverage': current['coverage']}
                    done = {row['route_id'] for row in current['episodes']}
                    if not repaired - done:
                        time.sleep(15)
                        continue
                cmd = [sys.executable, '-u', '-m', 'drone_nav.catalog_replay',
                       '--catalog', str(root / 'approved-routes.json'), '--split', split,
                       '--output', str(target), '--bridge', str(root / 'replay-bin/drone-stella-bridge'),
                       '--vocabulary', str(root / 'replay-bin/orb_vocab.fbow'), '--loss-recovery',
                       '--max-routes', '363', '--max-wall-seconds', '3500']
                for path in sources:
                    cmd.extend(['--source', str(path)])
                if (target / 'manifest.json').exists():
                    cmd.append('--resume')
                code = subprocess.run(cmd, cwd=source, env={**os.environ, 'OMP_NUM_THREADS': '2'},
                                      stdout=stream, stderr=subprocess.STDOUT).returncode
                if code:
                    raise RuntimeError(f'{split} replay failed ({code}); see {log}')
                manifest = json.loads((target / 'manifest.json').read_text())
                if manifest['status'] == 'complete':
                    return {'split': split, 'episodes': len(manifest['episodes']), 'coverage': manifest['coverage']}
                time.sleep(15)

    with concurrent.futures.ThreadPoolExecutor(max_workers=3) as pool:
        futures = [pool.submit(run, split) for split in ('train', 'validation', 'development')]
        results = [f.result() for f in futures]
    (root / 'replay-workers-complete.json').write_text(json.dumps(results, indent=2) + '\n')
    print(json.dumps(results), flush=True)


if __name__ == '__main__':
    main()
