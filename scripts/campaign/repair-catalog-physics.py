#!/usr/bin/env python3
"""Queue one simulator reflight at a time for failed reviewed physics attempts."""
from __future__ import annotations

import argparse
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import numpy as np


def manifests(root, pattern):
    for path in sorted(root.glob(pattern)):
        yield path, json.loads(path.read_text())


def v2_outcomes(root):
    rows = {}
    for path, manifest in manifests(root, 'capture-v2/*/shard-*/manifest.json'):
        for row in manifest['episodes'] + manifest['failures']:
            rows[row['route_id']] = (path, row)
    return rows


def repair_outcomes(root):
    rows, incomplete = {}, set()
    for path, manifest in manifests(root, 'capture-v3-repairs/*/*/manifest.json'):
        attempts = manifest['episodes'] + manifest['failures']
        if not attempts:
            incomplete.add(path)
        for row in attempts:
            rows[row['route_id']] = (path, row)
    return rows, incomplete


def retry_classification(path, row):
    if (row.get('reasons') != ['goal_not_reached'] or row.get('truncated') is not True
            or row.get('collision') is not False or row.get('out_of_bounds') is not False):
        return None
    with np.load(path.parent/row['directory']/'qa.npz', allow_pickle=False) as archive:
        trace = archive['physics_state']
    tail = trace[-min(len(trace), 8*240):, :2]
    if np.linalg.norm(np.ptp(tail, axis=0)) < .10:
        return 'stalled_on_reviewed_route'
    if np.linalg.norm(trace[-1, 10:12]) > .08:
        return 'still_moving_at_duration_cap'
    return None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--campaign-root', type=Path, required=True)
    parser.add_argument('--source', type=Path, required=True, help='Isolated checkout with the continuous teacher patch')
    parser.add_argument('--hours', type=float, default=8.)
    args = parser.parse_args()
    root, source = args.campaign_root.resolve(), args.source.resolve()
    catalog = root/'approved-routes.json'
    expected = {row['id'] for row in json.loads(catalog.read_text())['routes']}
    old_captures = {row['route_id'] for _, manifest in manifests(root, 'collection/*/shard-*/manifest.json')
                    for row in manifest['episodes'] if 'sha256' in row}
    status = root/'capture-v3-repairs'/'queue-status.json'
    status.parent.mkdir(parents=True, exist_ok=True)
    lock = (status.parent/'.queue.lock').open('a')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    deadline = time.monotonic()+args.hours*3600
    started = set()
    while time.monotonic() < deadline:
        original = v2_outcomes(root)
        repairs, incomplete = repair_outcomes(root)
        incomplete = {p for p in incomplete if p.parent.name not in started
                      and time.time()-p.stat().st_mtime <= 460}
        unresolved, queued = {}, {}
        recovered = {}
        for route_id, (path, row) in original.items():
            if row.get('physics_qualified') is not False:
                continue
            if route_id in repairs:
                repaired_path, repaired = repairs[route_id]
                if repaired.get('physics_qualified') is not True or 'sha256' not in repaired:
                    unresolved[route_id] = repaired.get('reason', 'repair_artifact_missing')
                else:
                    recovered[route_id] = str(repaired_path)
                continue
            if route_id in started:
                unresolved[route_id] = 'bounded_repair_did_not_complete'
                continue
            classification = retry_classification(path, row)
            if classification:
                queued[route_id] = (row['split'], classification)
            else:
                unresolved[route_id] = row.get('reason', 'unclassified_physics_failure')
        result = {'original_routes_seen': len(set(original) | old_captures), 'original_routes_expected': len(expected),
                  'recovered': recovered, 'incomplete_repairs': [str(p) for p in sorted(incomplete)],
                  'queued': queued, 'unresolved': unresolved}
        temporary = status.with_suffix('.tmp')
        temporary.write_text(json.dumps(result, sort_keys=True, indent=2)+'\n')
        temporary.replace(status)
        if queued and not incomplete:
            route_id, (split, classification) = next(iter(queued.items()))
            output = status.parent/split/route_id
            if output.exists():
                print(f'{route_id}: repair output already exists', flush=True)
                started.add(route_id)
                continue
            started.add(route_id)
            print(f'{route_id}: {classification}, continuous teacher reflight', flush=True)
            env = {**os.environ, 'OMP_NUM_THREADS': '1', 'VECLIB_MAXIMUM_THREADS': '1'}
            try:
                subprocess.run([sys.executable, '-m', 'drone_nav.catalog_collection',
                                '--catalog', str(catalog), '--output', str(output),
                                '--split', split, '--route-id', route_id, '--capture-only',
                                '--max-steps', '2400', '--max-routes', '1', '--max-wall-seconds', '420'],
                               env=env, cwd=source, check=True, timeout=460)
            except (subprocess.CalledProcessError, subprocess.TimeoutExpired) as exc:
                print(f'{route_id}: repair process failed: {exc}', flush=True)
            continue
        if expected <= (set(original) | old_captures) and not incomplete:
            lock.close()
            return
        time.sleep(30)
    lock.close()


if __name__ == '__main__':
    main()
