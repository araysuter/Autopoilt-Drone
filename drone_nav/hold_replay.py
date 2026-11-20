"""Replay physically held camera flights through the fixed Stella loss-recovery profile."""
from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import tempfile
import time
from types import SimpleNamespace

import numpy as np

from .attitude_collection import atomic_json, file_hash
from .catalog_collection import (
    SLAM_IMAGE_SIZE, SPLITS, STATE_FIELDS, TRACKING_GATE, RouteDeadline, camera_metadata,
    load_catalog, plan_record, tracking_quality,
)
from .catalog_replay import LOSS_RECOVERY_CONFIG, RAW_KEYS, coverage, frame_archive, make_replay_slam
from .hold_collection import HOLD_CONFIG, verify_hold

SCHEMA = 'catalog-stella-goalhold-velocity-v2'
REPLAY_VERSION = 'causal-held-camera-replay-v2'
SOURCE_NAMES = (
    'hold_collection.py', 'hold_replay.py', 'catalog_collection.py', 'catalog_replay.py',
    'planner_sim.py', 'attitude_sim.py', 'velocity_control.py', 'sim.py',
    'scene_suite.py', 'scenes.py', 'visual_slam.py', 'recovery96_env.py',
)
HOLD_QA = ('goal_hold_steps', 'goal_distance_m', 'horizontal_speed_m_s')
CAPTURE_SOURCE_NAMES = set(SOURCE_NAMES) - {'hold_replay.py', 'visual_slam.py'}


def _captures(sources, config):
    expected = {row['route_id']: row for row in config['plan']}
    found = {}
    for source in sources:
        blob = source.read_bytes()
        manifest = json.loads(blob)
        identity_fields = ('schema', 'catalog_sha256', 'split', 'plan', 'camera', 'state_fields', 'goal_hold')
        if (any(manifest.get(key) != config[key] for key in identity_fields)
                or manifest.get('physics_only') is not False or manifest.get('capture_only') is not True
                or any(manifest.get('source_hashes', {}).get(name) != config['source_hashes'][name]
                       for name in CAPTURE_SOURCE_NAMES)):
            raise ValueError(f'Incompatible held capture manifest: {source}')
        source_hash = hashlib.sha256(blob).hexdigest()
        for row in manifest['episodes']:
            route_id = row['route_id']
            planned = expected.get(route_id)
            if (planned is None or any(row.get(key) != value for key, value in planned.items())
                    or row.get('physics_qualified') is not True or row.get('directory') != route_id):
                raise ValueError(f'Invalid held capture provenance: {route_id}')
            root = source.parent.resolve()
            flight = (root / route_id).resolve()
            if flight.parent != root:
                raise ValueError(f'Held capture directory escapes its manifest: {route_id}')
            prior = found.get(route_id)
            if prior is not None:
                if any(prior[0][key] != row[key] for key in ('sha256', 'qa_sha256')):
                    raise ValueError(f'Conflicting held captures: {route_id}')
                continue
            found[route_id] = (row, flight, source_hash)
    return found


def verify_physics_timeline(qa, row, goal_xy):
    """Cross-check the 20 Hz hold measurements with their 240 Hz states."""
    n = row['n']
    states = qa['physics_state']
    actuator = qa['attitude_setpoints']
    if (states.shape != (12 * n + 1, 20) or actuator.shape != (12 * n, 4)
            or not np.isfinite(states).all() or not np.isfinite(actuator).all()):
        raise ValueError(f'Held flight lacks full 240 Hz physics or actuator evidence: {row["route_id"]}')
    endpoints = states[12::12]
    distances = np.linalg.norm(endpoints[:, :3] - np.r_[goal_xy, 1.], axis=1)
    speeds = np.linalg.norm(endpoints[:, 10:12], axis=1)
    qualified = (distances < HOLD_CONFIG['goal_radius_m']) & (speeds < HOLD_CONFIG['horizontal_speed_m_s'])
    consecutive = np.arange(1, n + 1)
    consecutive -= np.maximum.accumulate(np.where(qualified, 0, consecutive))
    if (not np.array_equal(qa['goal_hold_steps'], consecutive)
            or np.any(consecutive[:-1] >= HOLD_CONFIG['consecutive_controls'])
            or row['goal_radius_m'] != HOLD_CONFIG['goal_radius_m']
            or row.get('truncated') is not False
            or not np.allclose(qa['goal_distance_m'], distances, rtol=0, atol=1e-9)
            or not np.allclose(qa['horizontal_speed_m_s'], speeds, rtol=0, atol=1e-9)
            or float(qa['goal_distance_m'][-1]) != row['goal_distance_m']):
        raise ValueError(f'Held goal or speed measurements disagree with physics: {row["route_id"]}')


def _wait_for_frame(scheduled):
    # Studio coalesces longer sleeps by up to three control periods.
    # Short waits keep the schedule responsive, then spin for at most 1 ms.
    while scheduled - time.monotonic() > .001:
        time.sleep(.001)
    while time.monotonic() < scheduled:
        pass


def replay_hold_route(row, directory, source_hash, config, goal_xy, bridge, vocabulary, deadline):
    data_path, qa_path = directory / 'data.npz', directory / 'qa.npz'
    fingerprints = []
    for path, digest in ((data_path, row['sha256']), (qa_path, row['qa_sha256'])):
        fingerprints.append(path.stat())
        if file_hash(path) != digest:
            raise ValueError(f'Held capture checksum differs: {row["route_id"]}')
    with np.load(data_path, allow_pickle=False) as archive:
        data = {key: archive[key] for key in RAW_KEYS}
    with np.load(qa_path, allow_pickle=False) as archive:
        qa = {key: archive[key] for key in ('physics_state', 'smoothed_xy', 'attitude_setpoints',
                                           'timestamps', *HOLD_QA)}
    if any((prior.st_ino, prior.st_size, prior.st_mtime_ns, prior.st_ctime_ns)
           != (current.st_ino, current.st_size, current.st_mtime_ns, current.st_ctime_ns)
           for prior, current in zip(fingerprints, (data_path.stat(), qa_path.stat()))):
        raise ValueError(f'Held capture changed during load: {row["route_id"]}')
    n = row['n']
    if type(n) is not int or not 1 <= n <= 3000:
        raise ValueError('Invalid recorded number of control ticks')
    verify_hold(data, qa, row)
    verify_physics_timeline(qa, row, goal_xy)
    camera = config['camera']
    maps = np.empty((n, 3, 224, 224), dtype=np.uint8)
    statuses = []
    positions = np.full((n, 3), np.nan, dtype=np.float32)
    rotations = np.full((n, 3, 3), np.nan, dtype=np.float32)
    lineages = np.full(n, -1, dtype=np.int32)
    cadence = np.empty((n, 2), dtype=np.float64)
    metrics = np.empty((n, 3), dtype=np.float64)
    start = None
    with make_replay_slam(SimpleNamespace(slam_size=camera['width']), bridge=bridge,
                          vocabulary=vocabulary, mapper_config=config['mapper_config']) as slam:
        for index, (timestamp, rgb) in enumerate(frame_archive(data, n, camera)):
            if time.monotonic() >= deadline:
                raise RouteDeadline()
            if start is None:
                start = time.monotonic() - timestamp
            scheduled = start + timestamp
            if scheduled >= deadline:
                raise RouteDeadline()
            _wait_for_frame(scheduled)
            submitted = time.monotonic()
            response = slam.update(rgb, timestamp)
            cadence[index] = [(submitted - scheduled) * 1000, (time.monotonic() - scheduled) * 1000]
            raster = response.raster
            status = response.status
            if (raster.shape != maps.shape[1:] or raster.dtype != np.uint8 or raster.max() > 1
                    or status not in ('initializing', 'tracked', 'lost')
                    or (status != 'tracked' and (raster.any() or response.position is not None
                                                 or response.rotation is not None))):
                raise ValueError('Held replay mapper returned an invalid raster or tracking state')
            if status == 'tracked':
                if (response.position is None or response.position.shape != (3,)
                        or response.rotation is None or response.rotation.shape != (3, 3)
                        or not np.isfinite(response.position).all() or not np.isfinite(response.rotation).all()):
                    raise ValueError('Tracked mapper sample lacks a finite camera pose')
                positions[index] = response.position
                rotations[index] = response.rotation
                lineages[index] = response.map_lineage
            maps[index] = raster
            statuses.append(status)
            metrics[index] = [response.inliers, response.landmarks, response.processing_ms]

    quality, reason = tracking_quality(statuses, metrics, row['path_length_m'], row['scenario'], n)
    data.update(slam_raster=maps, slam_status=np.asarray(statuses, dtype='U12'))
    qa.update(slam_metrics=metrics, slam_camera_position=positions, slam_camera_rotation=rotations,
              slam_map_lineage=lineages, slam_live_cadence_ms=cadence)
    record = {key: value for key, value in row.items()
              if key not in ('stage', 'reason', 'reasons', 'sha256', 'qa_sha256')}
    elapsed = float(data['timestamps'][-1] + cadence[-1, 1] / 1000)
    record.update(quality, physics_qualified=True, tracking_failure=reason, tracking_degraded=reason is not None,
                  cadence={'target_fps': camera['fps'], 'wall_elapsed_s': elapsed,
                           'achieved_fps': n / elapsed,
                           'deadline_misses': int(np.count_nonzero(cadence[:, 1] > 1000 / camera['fps'])),
                           'submission_lag_ms_p50_p95': np.percentile(cadence[:, 0], [50, 95]).tolist(),
                           'completion_lag_ms_p50_p95': np.percentile(cadence[:, 1], [50, 95]).tolist()},
                  raw_capture={'manifest_sha256': source_hash, 'data_sha256': row['sha256'],
                               'qa_sha256': row['qa_sha256']})
    return record, data, qa


def _artifact_hashes(output, row):
    directory = (output / row['directory']).resolve()
    if directory.parent != output or row['directory'] != row['route_id']:
        raise ValueError(f'Invalid replay artifact path: {row["route_id"]}')
    for filename, digest in (('data.npz', 'sha256'), ('qa.npz', 'qa_sha256')):
        if file_hash(directory / filename) != row[digest]:
            raise ValueError(f'Existing replay artifact changed: {row["route_id"]}')


def _publish(output, record, data, qa):
    route_id = record['route_id']
    with tempfile.TemporaryDirectory(prefix='.hold-replay-', dir=output) as temp:
        staged = Path(temp) / route_id
        staged.mkdir()
        np.savez_compressed(staged / 'data.npz', **data)
        np.savez_compressed(staged / 'qa.npz', **qa)
        record.update(directory=route_id, sha256=file_hash(staged / 'data.npz'),
                      qa_sha256=file_hash(staged / 'qa.npz'))
        target = output / route_id
        marker = '.hold-replay-owned'
        if target.exists():
            if target.is_symlink() or not (target / marker).is_file():
                raise ValueError(f'Replay would overwrite an unrelated directory: {target}')
            target.rename(Path(temp) / 'uncommitted')
        (staged / marker).touch()
        staged.rename(target)


def replay(catalog, output, split, sources, *, bridge, vocabulary, slam_size=SLAM_IMAGE_SIZE,
           max_routes=1, max_wall_seconds=300., route_ids=None, resume=False):
    if (not sources or max_routes < 1 or not 0 < max_wall_seconds <= 3600
            or not os.access(bridge, os.X_OK) or not Path(vocabulary).is_file()):
        raise ValueError('Provide held capture sources, Stella executable and vocabulary, and bounded replay settings')
    catalog_sha, routes = load_catalog(catalog)
    split_routes = {route['id']: route for route in routes if route['split'] == split}
    plan = [plan_record(route) for route in split_routes.values()]
    expected = {row['route_id'] for row in plan}
    if not expected or (route_ids and not set(route_ids) <= expected):
        raise ValueError('Replay selection must belong to the chosen catalog split')
    config = dict(
        schema=SCHEMA, replay_version=REPLAY_VERSION, replay_realtime=True, split=split,
        pacing_profile='monotonic-bounded-wait-v1',
        catalog_sha256=catalog_sha, physics_only=False, capture_only=False, plan=plan,
        camera=camera_metadata(slam_size), state_fields=list(STATE_FIELDS), max_steps=3000,
        tracking_gate=TRACKING_GATE, mapper_config=LOSS_RECOVERY_CONFIG, goal_hold=HOLD_CONFIG,
        stella=dict(bridge_sha256=file_hash(bridge), vocabulary_sha256=file_hash(vocabulary)),
        source_hashes={name: file_hash(Path(__file__).with_name(name)) for name in SOURCE_NAMES},
    )
    captures = _captures(sources, config)
    output = Path(output).expanduser().resolve()
    if output.is_relative_to(Path('/Volumes')):
        from .training import mounted_nas

        ancestor = output
        while not ancestor.exists():
            ancestor = ancestor.parent
        mounted_nas(ancestor)
    output.mkdir(parents=True, exist_ok=True)
    destination = output / 'manifest.json'
    with (output / '.hold-replay.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if destination.exists() != resume:
            raise ValueError('Choose a fresh replay directory or explicitly resume')
        if resume:
            manifest = json.loads(destination.read_text())
            if any(manifest.get(key) != value for key, value in config.items()):
                raise ValueError('Resume replay configuration or candidate source differs')
            for row in manifest['episodes']:
                _artifact_hashes(output, row)
        else:
            manifest = {**config, 'status': 'collecting', 'episodes': [], 'failures': [], 'coverage': coverage([])}
            atomic_json(destination, manifest)
        completed = {row['route_id'] for row in manifest['episodes']}
        selected = set(route_ids) if route_ids else expected
        pending = [row['route_id'] for row in plan if row['route_id'] in selected
                   and row['route_id'] in captures and row['route_id'] not in completed]
        deadline = time.monotonic() + max_wall_seconds
        for route_id in pending[:max_routes]:
            try:
                record, data, qa = replay_hold_route(
                    *captures[route_id], config, split_routes[route_id]['goal'], bridge, vocabulary, deadline,
                )
            except RouteDeadline:
                break
            _publish(output, record, data, qa)
            manifest['episodes'].append(record)
            manifest['coverage'] = coverage(manifest['episodes'])
            atomic_json(destination, manifest)
            print(f'{route_id}: {record["tracked_frames"]}/{record["n"]} tracked, '
                  f'{record["goal_hold_steps"]} held controls', flush=True)
        manifest['status'] = 'complete' if len(manifest['episodes']) == len(plan) else 'collecting'
        atomic_json(destination, manifest)
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--catalog', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--split', choices=SPLITS, required=True)
    parser.add_argument('--source', dest='sources', type=Path, action='append', required=True)
    parser.add_argument('--bridge', required=True)
    parser.add_argument('--vocabulary', required=True)
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--route-id', dest='route_ids', action='append')
    parser.add_argument('--max-routes', type=int, default=1)
    parser.add_argument('--max-wall-seconds', type=float, default=300.)
    args = parser.parse_args()
    manifest = replay(**vars(args))
    print(json.dumps(dict(status=manifest['status'], replayed=len(manifest['episodes']),
                          planned=len(manifest['plan']))))


if __name__ == '__main__':
    main()
