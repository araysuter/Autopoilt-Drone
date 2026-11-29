"""Validate catalogue provenance and load causal student inputs in flight order."""
from __future__ import annotations

import json
from pathlib import Path
import re

import numpy as np
import torch

from . import simulator_goal_history, simulator_goal_velocity, simulator_gps
from .levit_training import digest
from .real_slam_model import MAP_SHAPE, policy_raster

DATA_CONTRACT = 'catalog-stella-velocity-v1'
GOALHOLD_DATA_CONTRACT = 'catalog-stella-goalhold-velocity-v2'
LIVE_GOAL_DATA_CONTRACT = 'catalog-stella-goalhold-live-goal-v3'
GROUND_GOAL_DATA_CONTRACT = 'catalog-stella-goalhold-ground-goal-v4'


def load_episode(record, *, map_size=224):
    if record.get('improved_correction'):
        from .improved_correction_data import load
        return load(record, map_size)
    path = record['path']
    contract = record.get('dataset_contract')
    from . import dense_stella

    dense = contract in (dense_stella.DATA_CONTRACT, dense_stella.HISTORY_DATA_CONTRACT)
    if dense != ('dense_maps_path' in record) or (dense and map_size != 96):
        raise ValueError('Dense Stella map source or output size disagrees with episode contract')
    retained_ground_state = record.get('_prepared_ground_goal_state')
    if signature(path) != record['signature']:
        raise ValueError(f'Changed flight data: {path}')
    with np.load(path, allow_pickle=False) as data:
        frames, states, maps, actions, timestamps, statuses = (
            data[name] for name in ('frames', 'state', 'slam_raster', 'actions', 'timestamps', 'slam_status'))
        if contract == GROUND_GOAL_DATA_CONTRACT and retained_ground_state is None:
            ground_inputs = {
                'frames': frames, 'state': states, 'actions': actions, 'timestamps': timestamps,
                'slam_frame_jpeg_bytes': data['slam_frame_jpeg_bytes'],
                'slam_frame_jpeg_offsets': data['slam_frame_jpeg_offsets'],
            }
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
    if dense or contract in (simulator_gps.DATA_CONTRACT, simulator_goal_velocity.DATA_CONTRACT, simulator_goal_history.DATA_CONTRACT):
        features = np.frombuffer(record['gps_features'], dtype=np.float32).reshape(n, 5)
        states = simulator_gps.policy_state(states, features)
        if dense or contract in (simulator_goal_velocity.DATA_CONTRACT, simulator_goal_history.DATA_CONTRACT):
            velocity = np.frombuffer(record['velocity_features'], dtype=np.float32).reshape(n, 2)
            states = simulator_goal_velocity.append_state(states, velocity)
        if contract in (simulator_goal_history.DATA_CONTRACT, dense_stella.HISTORY_DATA_CONTRACT):
            history = simulator_goal_history.ExposureHistory()
            rates = np.stack([history.update(t, gps) for t, gps in zip(timestamps, features)])
            states = np.concatenate((states, rates), axis=1)
    if contract in (LIVE_GOAL_DATA_CONTRACT, GROUND_GOAL_DATA_CONTRACT):
        from .real_slam_live_goal_data import replay_goal_states, replay_ground_goal_states

        qa_path = record['qa_path']
        if signature(qa_path) != record['qa_signature']:
            raise ValueError(f'Changed flight QA: {qa_path}')
        if contract == GROUND_GOAL_DATA_CONTRACT:
            if retained_ground_state is None:
                states = replay_ground_goal_states(ground_inputs, json.loads(record['ground_camera_json']),
                                                   statuses, qa_path)
            else:
                states = np.frombuffer(retained_ground_state, dtype=np.float32).reshape(states.shape).copy()
        else:
            states = replay_goal_states(states, timestamps, statuses, qa_path,
                                        camera_pitch_deg=record['camera_pitch_deg'])
        if not np.isfinite(states).all() or not np.isin(states[:, 8], (0., 1.)).all():
            raise ValueError(f'Invalid live goal replay features: {path}')
        if signature(qa_path) != record['qa_signature'] or signature(path) != record['signature']:
            raise ValueError(f'Changed flight inputs during goal replay: {path}')
    if dense:
        from .dense_stella_data import load_dense_maps
        sidecar = record['dense_maps_path']
        if signature(sidecar) != record['dense_maps_signature']:
            raise ValueError('Dense Stella episode changed')
        policy_maps = load_dense_maps(sidecar)
        if (policy_maps.shape != (n, 3, 96, 96) or policy_maps.dtype != np.uint8
                or np.any(policy_maps > 1) or signature(sidecar) != record['dense_maps_signature']):
            raise ValueError('Invalid dense Stella map frames')
    else:
        policy_maps = policy_raster(maps, map_size)
    return {name: torch.from_numpy(value) for name, value in
            (('images', frames), ('state', states), ('maps', policy_maps), ('actions', actions))}


def retain_prepared_ground_goal_state(record, episode):
    """Keep the checked conversion in memory across epochs, without caching the JPEGs."""
    if record.get('dataset_contract') == GROUND_GOAL_DATA_CONTRACT:
        record['_prepared_ground_goal_state'] = episode['state'].numpy().tobytes()


def verify_replay_qa(record):
    """Cross-check mapper evidence without sending diagnostic pose to the learner."""
    from .catalog_collection import tracking_quality

    with np.load(record['path'], allow_pickle=False) as data:
        stamps = data['timestamps']
        statuses = data['slam_status'].tolist()
        packed = data['slam_frame_jpeg_bytes']
        offsets = data['slam_frame_jpeg_offsets']
    n = record['n']
    tracked = np.asarray(statuses) == 'tracked'
    with np.load(record['qa_path'], allow_pickle=False) as qa:
        measures = qa['slam_metrics']
        pose, rotation = qa['slam_camera_position'], qa['slam_camera_rotation']
        lineage, cadence = qa['slam_map_lineage'], qa['slam_live_cadence_ms']
        if not np.array_equal(qa['timestamps'], stamps):
            raise ValueError('Replay QA timestamps differ from policy inputs')
    if (packed.ndim != 1 or packed.dtype != np.uint8 or offsets.shape != (n + 1,)
            or offsets.dtype != np.int64 or offsets[0] != 0 or offsets[-1] != len(packed)
            or np.any(np.diff(offsets) <= 0) or signature(record['path']) != record['signature'] or signature(record['qa_path']) != record['qa_signature']
            or measures.shape != (n, 3) or not np.isfinite(measures).all() or np.any(measures < 0)
            or pose.shape != (n, 3) or rotation.shape != (n, 3, 3)
            or not np.isfinite(pose[tracked]).all() or not np.isfinite(rotation[tracked]).all()
            or not np.isnan(pose[~tracked]).all() or not np.isnan(rotation[~tracked]).all()
            or lineage.shape != (n,) or lineage.dtype != np.int32 or np.any(lineage[~tracked] != -1)
            or np.any(lineage[tracked] < 0) or np.any(np.diff(lineage[tracked]) < 0)
            or cadence.shape != (n, 2) or cadence.dtype != np.float64 or not np.isfinite(cadence).all()
            or np.any(cadence[:, 1] < cadence[:, 0])):
        raise ValueError(f'Invalid causal replay QA: {record["route_id"]}')
    expected_ms = 1000 / 20
    elapsed = stamps[-1] + cadence[-1, 1] / 1000
    receipt = record['cadence']
    if (elapsed <= 0 or receipt['target_fps'] != 20
            or not np.isclose(receipt['wall_elapsed_s'], elapsed) or not np.isclose(receipt['achieved_fps'], n / elapsed)
            or receipt['deadline_misses'] != int(np.count_nonzero(cadence[:, 1] > expected_ms))
            or not np.allclose(receipt['submission_lag_ms_p50_p95'], np.percentile(cadence[:, 0], [50, 95]))
            or not np.allclose(receipt['completion_lag_ms_p50_p95'], np.percentile(cadence[:, 1], [50, 95]))):
        raise ValueError(f'Replay cadence receipt differs: {record["route_id"]}')
    quality, reason = tracking_quality(statuses, measures, record['path_length_m'], record['scenario'], n)
    if (any(record.get(key) != value for key, value in quality.items() if key != 'slam_latency_ms_p50_p95')
            or not np.allclose(record['slam_latency_ms_p50_p95'], quality['slam_latency_ms_p50_p95'])
            or record['tracking_failure'] != reason or record['tracking_degraded'] is not (reason is not None)):
        raise ValueError(f'Replay tracking evidence differs: {record["route_id"]}')
    return int(np.count_nonzero(np.diff(lineage[tracked])))


def signature(path):
    stat = path.stat()
    return stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns


def manifest_records(path, split, routes, catalog_hash, stella, camera, mapper_config, guard, *,
                     dataset_contract=DATA_CONTRACT):
    from .catalog_collection import STATE_FIELDS, TRACKING_GATE, plan_record
    from .catalog_replay import REPLAY_VERSION, coverage

    if dataset_contract not in (DATA_CONTRACT, GOALHOLD_DATA_CONTRACT, LIVE_GOAL_DATA_CONTRACT,
                                GROUND_GOAL_DATA_CONTRACT):
        raise ValueError('Unknown learner dataset contract')
    goalhold = dataset_contract != DATA_CONTRACT
    archive_schema = GOALHOLD_DATA_CONTRACT if goalhold else DATA_CONTRACT
    if goalhold:
        from .hold_replay import REPLAY_VERSION, SOURCE_NAMES
        from .real_slam_goalhold_data import verify_goalhold_evidence, verify_goalhold_manifest
    manifest = json.loads(path.read_text())
    if (split not in ('train', 'validation', 'development') or manifest.get('schema') != archive_schema
            or manifest.get('split') != split or manifest.get('catalog_sha256') != catalog_hash
            or manifest.get('status') != 'complete' or manifest.get('physics_only') is not False
            or manifest.get('capture_only') is not False or manifest.get('replay_realtime') is not True
            or manifest.get('replay_version') != REPLAY_VERSION or manifest.get('mapper_config') != mapper_config
            or manifest.get('stella') != stella or manifest.get('camera') != camera
            or manifest.get('state_fields') != list(STATE_FIELDS) or manifest.get('tracking_gate') != TRACKING_GATE):
        raise ValueError(f'Wrong data contract, split, or catalogue: {path}')
    plan = [plan_record(r) for r in routes if r['split'] == split]
    if manifest.get('plan') != plan:
        raise ValueError(f'Collection plan differs from the reviewed catalogue: {path}')
    expected = {row['route_id']: row for row in plan}
    if goalhold:
        goalhold_routes = {route['id']: route for route in routes if route['split'] == split}
    if dataset_contract == GROUND_GOAL_DATA_CONTRACT:
        ground_camera_json = json.dumps(camera, sort_keys=True)
    source_hashes = manifest.get('source_hashes', {})
    module_dir = Path(__file__).parent
    names = ('catalog_collection.py', 'catalog_replay.py', 'planner_sim.py', 'attitude_sim.py', 'velocity_control.py',
             'sim.py', 'scene_suite.py', 'scenes.py', 'visual_slam.py')
    if goalhold:
        verify_goalhold_manifest(manifest)
        names = SOURCE_NAMES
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
        if (row.get('physics_qualified') is not True or type(tracked) is not int
                or not 0 <= tracked <= n or row['tracked_fraction'] != tracked / n
                or row.get('collision') is not False or row.get('out_of_bounds') is not False
                or row.get('truncated') is not False or not row['goal_distance_m'] < row['goal_radius_m']
                or not row['physics_clearance_m'] >= row['required_clearance_m']
                or not .5 <= min(row['altitude_range_m']) <= max(row['altitude_range_m']) <= 1.5):
            raise ValueError(f'Flight quality differs: {row["route_id"]}')
        capture = row['raw_capture']
        hashes = (capture.get('manifest_sha256'), capture.get('data_sha256'), capture.get('qa_sha256'))
        if not all(isinstance(value, str) and re.fullmatch(r'[0-9a-f]{64}', value) for value in hashes):
            raise ValueError(f'Missing raw capture lineage: {row["route_id"]}')
        source = (root / row['directory'] / 'data.npz').resolve()
        qa = (root / row['directory'] / 'qa.npz').resolve()
        if row['directory'] != row['route_id'] or not source.is_relative_to(root) or not qa.is_relative_to(root):
            raise ValueError(f'Invalid flight or QA path: {row["route_id"]}')
        before, qa_before = signature(source), signature(qa)
        if (digest(source) != row['sha256'] or digest(qa) != row['qa_sha256']
                or signature(source) != before or signature(qa) != qa_before):
            raise ValueError(f'Flight or replay QA checksum differs: {source}')
        records.append({**row, 'path': source, 'signature': before, 'qa_path': qa, 'qa_signature': qa_before})
        records[-1].pop('disturbed_launch', None)
        if goalhold:
            records[-1]['disturbed_launch'] = verify_goalhold_evidence(
                records[-1], route=goalhold_routes[row['route_id']])
        if dataset_contract == LIVE_GOAL_DATA_CONTRACT:
            records[-1]['dataset_contract'] = dataset_contract
            records[-1]['camera_pitch_deg'] = camera['pitch_deg']
        elif dataset_contract == GROUND_GOAL_DATA_CONTRACT:
            records[-1]['dataset_contract'] = dataset_contract
            records[-1]['ground_camera_json'] = ground_camera_json
    if not records or len({record['path'] for record in records}) != len(records):
        raise ValueError(f'Missing flight arrays or shared paths: {path}')
    measured = coverage(accepted)
    if manifest.get('coverage') != measured:
        raise ValueError(f'Replay tracking coverage differs: {path}')
    return records, measured
