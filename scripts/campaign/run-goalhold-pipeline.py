#!/usr/bin/env python3
"""Resume bounded held-flight capture and causal replay in isolated phases."""
import argparse
from concurrent.futures import ThreadPoolExecutor, wait, FIRST_COMPLETED
import fcntl
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import threading
import time

COUNTS = {'train': 203, 'validation': 140, 'development': 20}
SCHEMA = 'catalog-stella-goalhold-velocity-v2'


def atomic(path, value):
    tmp = path.with_name(path.name + '.tmp')
    tmp.write_text(json.dumps(value, indent=2) + '\n')
    os.replace(tmp, path)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', type=Path, required=True)
    args = parser.parse_args()
    root = args.root.resolve()
    source, catalog = root / 'source', root / 'approved-routes.json'
    routes = json.loads(catalog.read_text())['routes']
    inventory = json.loads((root / 'original-manifest-inventory.json').read_text())
    sources = [Path(row['path']) for row in inventory['manifests']]
    status = {'schema': 'goalhold-pipeline-status-v2', 'state': 'running', 'stage': 'capture', 'splits': {}}
    failed = threading.Event()
    env = {**os.environ, 'PYTHONUNBUFFERED': '1', 'OMP_NUM_THREADS': '2', 'OPENBLAS_NUM_THREADS': '1',
           'PYTHONPATH': f"{source}:{Path.home() / 'ai/drone-levit-001/.runtime/model-deps'}"}

    def snapshot():
        for split, total in COUNTS.items():
            files = list((root / 'capture' / split).glob('shard-*/manifest.json'))
            raw = [json.loads(p.read_text()) for p in files]
            replay_path = root / 'collection' / split / 'manifest.json'
            replay = json.loads(replay_path.read_text()) if replay_path.exists() else {}
            replay_shards = [json.loads(p.read_text()) for p in
                             (root / 'replay-shards' / split).glob('shard-*/manifest.json')]
            status['splits'][split] = {'capture_recorded': sum(len(m['episodes']) for m in raw),
                'capture_total': total, 'replay_recorded': (len(replay['episodes']) if replay else
                    sum(len(m['episodes']) for m in replay_shards)), 'replay_total': total,
                'physical_failures': [x['route_id'] for m in raw for x in m['failures']]}
        status['updated_unix'] = time.time()
        atomic(root / 'pipeline-status.json', status)

    def run_capture(split, shard, selected):
        output = root / 'capture' / split / f'shard-{shard:02d}'
        output.parent.mkdir(parents=True, exist_ok=True)
        cmd = [sys.executable, '-u', '-m', 'drone_nav.hold_collection', '--catalog', str(catalog),
               '--output', str(output), '--split', split, '--max-routes', '4',
               '--max-wall-seconds', '3500']
        for route in selected:
            cmd += ['--route-id', route]
        for manifest in sources:
            cmd += ['--source', str(manifest)]
        with (root / f'capture-{split}-{shard:02d}.log').open('a') as log:
            while True:
                if failed.is_set():
                    return
                if output.exists():
                    with (output / '.hold.lock').open('a') as shard_lock:
                        fcntl.flock(shard_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                        manifest_path = output / 'manifest.json'
                        if not manifest_path.is_file():
                            raise RuntimeError(f'Existing shard has no manifest: {output}')
                        existing = json.loads(manifest_path.read_text())
                        done = {r['route_id'] for r in existing['episodes'] + existing['failures']}
                        if existing['failures']:
                            raise RuntimeError(f'{split} capture shard {shard} contains physics failures')
                        for item in output.iterdir():
                            if item.is_dir() and not item.name.startswith('.'):
                                if item.name not in selected:
                                    raise RuntimeError(f'Foreign directory in capture shard: {item}')
                                if item.name not in done:
                                    recovery = root / 'interrupted-captures' / split / f'shard-{shard:02d}' / str(time.time_ns())
                                    recovery.mkdir(parents=True, exist_ok=False)
                                    item.rename(recovery / item.name)
                        if set(selected) <= done:
                            return
                call = cmd + (['--resume'] if output.exists() else [])
                proc = subprocess.run(call, cwd=source, env=env, stdout=log, stderr=subprocess.STDOUT)
                if proc.returncode:
                    failed.set()
                    raise RuntimeError(f'{split} capture shard {shard} exited {proc.returncode}')
                m = json.loads((output / 'manifest.json').read_text())
                done = {r['route_id'] for r in m['episodes'] + m['failures']}
                if m['failures']:
                    failed.set()
                    raise RuntimeError(f'{split} capture shard {shard} has {len(m["failures"])} physics failures')
                if set(selected) <= done:
                    return

    def run_replay(split, shard, selected):
        output = root / 'replay-shards' / split / f'shard-{shard:02d}'
        manifests = sorted((root / 'capture' / split).glob('shard-*/manifest.json'))
        cmd = [sys.executable, '-u', '-m', 'drone_nav.hold_replay', '--catalog', str(catalog),
               '--output', str(output), '--split', split, '--bridge', str(root / 'replay-bin/drone-stella-bridge'),
               '--vocabulary', str(root / 'replay-bin/orb_vocab.fbow'), '--max-routes', str(len(selected)),
               '--max-wall-seconds', '3500']
        for route in selected:
            cmd += ['--route-id', route]
        for manifest in manifests:
            cmd += ['--source', str(manifest)]
        with (root / f'replay-{split}-{shard:02d}.log').open('a') as log:
            while True:
                if failed.is_set():
                    return
                proc = subprocess.run(cmd + (['--resume'] if (output / 'manifest.json').exists() else []),
                                      cwd=source, env=env, stdout=log, stderr=subprocess.STDOUT)
                if proc.returncode:
                    failed.set()
                    raise RuntimeError(f'{split} replay exited {proc.returncode}')
                m = json.loads((output / 'manifest.json').read_text())
                if m['schema'] != SCHEMA or m['failures']:
                    raise ValueError(f'{split} replay shard has wrong schema or failures')
                if set(selected) <= {r['route_id'] for r in m['episodes']}:
                    return

    def phase(jobs, fn):
        with ThreadPoolExecutor(max_workers=len(jobs)) as pool:
            pending = {pool.submit(fn, *job) for job in jobs}
            while pending:
                done, pending = wait(pending, timeout=10, return_when=FIRST_COMPLETED)
                snapshot()
                for future in done:
                    future.result()

    with (root / 'pipeline.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            jobs = []
            for split, count in [('train', 3), ('validation', 2), ('development', 1)]:
                ids = [r['id'] for r in routes if r['split'] == split]
                if len(ids) != COUNTS[split]:
                    raise ValueError(f'{split} catalog count differs')
                jobs.extend((split, n, ids[n::count]) for n in range(count))
            snapshot()
            phase(jobs, run_capture)
            status['stage'] = 'waiting_replay_qualification'
            snapshot()
            qualification = root / 'replay-qualified.json'
            while not qualification.exists():
                time.sleep(15)
                snapshot()
            approved = json.loads(qualification.read_text())
            actual = hashlib.sha256((source / 'drone_nav/hold_replay.py').read_bytes()).hexdigest()
            if approved.get('sha256') != actual or approved.get('qualified') is not True:
                raise ValueError('Replay source does not match the qualification receipt')
            status['stage'] = 'replay'
            snapshot()
            phase(jobs, run_replay)
            status['stage'] = 'assembly'
            snapshot()
            for split in COUNTS:
                command = [sys.executable, '-u', '-m', 'drone_nav.hold_assemble', '--catalog', str(catalog),
                           '--output', str(root / 'collection' / split), '--split', split]
                for path in sorted((root / 'replay-shards' / split).glob('shard-*/manifest.json')):
                    command += ['--shard', str(path)]
                subprocess.run(command, cwd=source, env=env, check=True)
            status.update(state='complete', stage='complete')
            snapshot()
        except BaseException as exc:
            status.update(state='failed', error=f'{type(exc).__name__}: {exc}')
            snapshot()
            raise


if __name__ == '__main__':
    main()
