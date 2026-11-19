"""Validate catalogue provenance and load causal student inputs in flight order."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch

from .levit_training import digest
from .real_slam_model import MAP_SHAPE

DATA_CONTRACT = 'catalog-stella-velocity-v1'


def load_episode(record):
    path = record['path']
    if signature(path) != record['signature']:
        raise ValueError(f'Changed flight data: {path}')
    with np.load(path, allow_pickle=False) as data:
        frames, states, maps, actions, timestamps, statuses = (
            data[name] for name in ('frames', 'state', 'slam_raster', 'actions', 'timestamps', 'slam_status'))
    if signature(path) != record['signature']:
        raise ValueError(f'Changed flight during read: {path}')
    n = record['n']
    arrays = ((frames, (n, 224, 224, 3), np.uint8), (states, (n, 13), np.float32),
              (maps, (n, *MAP_SHAPE), np.uint8), (actions, (n, 3), np.float32),
              (timestamps, (n,), np.float64))
    if any(a.shape != shape or a.dtype != dtype for a, shape, dtype in arrays):
        raise ValueError(f'Misaligned flight arrays: {path}')
    if (not np.isfinite(states).all() or not np.isfinite(actions).all() or np.any(np.abs(actions) > 1.000001)
            or not np.allclose(timestamps, np.arange(n) / 20, rtol=0, atol=1e-7)):
        raise ValueError(f'Invalid state, action or camera times: {path}')
    if (statuses.shape != (n,) or not np.isin(statuses, ('initializing', 'tracked', 'lost')).all()
            or int(np.count_nonzero(statuses == 'tracked')) != record['tracked_frames']):
        raise ValueError(f'Invalid Stella tracking status: {path}')
    if np.any(states[:, [8, 12]]) or not np.array_equal(states[:, :3], np.broadcast_to(states[0, :3], (n, 3))):
        raise ValueError(f'Unexpected dynamic mission target or unavailable telemetry: {path}')
    if maps.max() > 1 or any(np.any(frame) for frame, state in zip(maps, statuses) if state != 'tracked'):
        raise ValueError(f'Stale Stella raster: {path}')
    return {name: torch.from_numpy(value) for name, value in
            (('images', frames), ('state', states), ('maps', maps), ('actions', actions))}


def signature(path):
    stat = path.stat()
    return stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns


def manifest_records(path, split, routes, catalog_hash, stella, camera, guard):
    from .catalog_collection import STATE_FIELDS, TRACKING_GATE, plan_record
    manifest = json.loads(path.read_text())
    if (split not in ('train', 'validation', 'development') or manifest.get('schema') != DATA_CONTRACT
            or manifest.get('split') != split or manifest.get('catalog_sha256') != catalog_hash
            or manifest.get('status') != 'complete' or manifest.get('physics_only') is not False
            or manifest.get('stella') != stella or manifest.get('camera') != camera
            or manifest.get('state_fields') != list(STATE_FIELDS) or manifest.get('tracking_gate') != TRACKING_GATE):
        raise ValueError(f'Wrong data contract, split, or catalogue: {path}')
    plan = [plan_record(r) for r in routes if r['split'] == split]
    if manifest.get('plan') != plan:
        raise ValueError(f'Collection plan differs from the reviewed catalogue: {path}')
    expected = {row['route_id']: row for row in plan}
    source_hashes = manifest.get('source_hashes', {})
    module_dir = Path(__file__).parent
    names = ('catalog_collection.py', 'planner_sim.py', 'attitude_sim.py', 'velocity_control.py',
             'sim.py', 'scene_suite.py', 'scenes.py', 'visual_slam.py')
    if any(source_hashes.get(name) != digest(module_dir / name) for name in names):
        raise ValueError(f'Collection source hashes differ: {path}')
    accepted, failures = manifest['episodes'], manifest['failures']
    if failures:
        raise ValueError(f'All reviewed flights must complete and qualify: {path}')
    outcome_ids = [row['route_id'] for row in accepted + failures]
    if set(outcome_ids) != set(expected) or len(outcome_ids) != len(expected):
        raise ValueError(f'Incomplete or duplicated collection outcomes: {path}')
    root = path.parent.resolve()
    records = []
    for row in accepted:
        guard()
        route = expected[row['route_id']]
        if any(row.get(key) != value for key, value in route.items()):
            raise ValueError(f'Flight provenance differs: {row["route_id"]}')
        n = row['n']
        tracked = row['tracked_frames']
        if type(n) is not int or not 1 <= n <= manifest['max_steps'] <= 3000:
            raise ValueError(f'Invalid flight length: {row["route_id"]}')
        if (type(tracked) is not int or not 0 <= tracked <= n or row['tracked_fraction'] != tracked / n
                or row.get('collision') is not False or row.get('out_of_bounds') is not False
                or row.get('truncated') is not False or not row['goal_distance_m'] < row['goal_radius_m']
                or not row['physics_clearance_m'] >= row['required_clearance_m']):
            raise ValueError(f'Flight quality differs: {row["route_id"]}')
        qualified = (tracked >= TRACKING_GATE['min_tracked_frames']
                     and row['tracked_fraction'] >= TRACKING_GATE['min_tracked_fraction']
                     and row['longest_consecutive_tracking_loss_s'] <= TRACKING_GATE['max_consecutive_loss_s_after_initialization'])
        cold_gate = TRACKING_GATE['short_cold_start']
        cold = (not qualified and row['scenario'] in cold_gate['scenarios']
                and 0 < row['path_length_m'] <= cold_gate['max_path_length_m']
                and n <= cold_gate['max_controls'])
        if not (qualified or cold) or row.get('slam_qualified') is not qualified or row.get('cold_start_sample') is not cold:
            raise ValueError(f'Stella tracking qualification differs: {row["route_id"]}')
        source = (root / row['directory'] / 'data.npz').resolve()
        if row['directory'] != row['route_id'] or not source.is_relative_to(root):
            raise ValueError(f'Invalid flight path or length: {row["route_id"]}')
        before = signature(source)
        if digest(source) != row['sha256'] or signature(source) != before:
            raise ValueError(f'Flight file hash differs: {source}')
        records.append({**row, 'path': source, 'signature': before})
    if not records or len({record['path'] for record in records}) != len(records):
        raise ValueError(f'Missing flight arrays or shared paths: {path}')
    return records
