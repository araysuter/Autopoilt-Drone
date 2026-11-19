"""Replay immutable, physically qualified camera flights with one causal Stella candidate."""
from __future__ import annotations

import argparse
import fcntl
import hashlib
from io import BytesIO
import json
import os
from pathlib import Path
import tempfile
import time
from types import SimpleNamespace

import numpy as np

from .attitude_collection import atomic_json, file_hash
from .catalog_collection import (
    SCHEMA, SPLITS, STATE_FIELDS, TRACKING_GATE, RouteDeadline, camera_metadata,
    load_catalog, make_slam, plan_record, tracking_quality,
)

RAW_KEYS = ('frames', 'state', 'timestamps', 'actions', 'slam_frame_jpeg_bytes', 'slam_frame_jpeg_offsets')
REPLAY_VERSION = 'causal-camera-replay-v1'
LOSS_RECOVERY_CONFIG = dict(reset_after_tracking_loss_seconds=1., tracking_confirmation_frames=3,
                            fixed_initializer_seed=True)


def make_replay_slam(env, *, bridge, vocabulary, mapper_config):
    """Shared between recorded 20 Hz replay and closed-loop evaluation."""
    if mapper_config == {}:
        return make_slam(env, bridge=bridge, vocabulary=vocabulary)
    if mapper_config != LOSS_RECOVERY_CONFIG:
        raise ValueError('Unrecognized replay mapper configuration')
    from .visual_slam import StellaVisualSlam

    camera = camera_metadata(env.slam_size)
    return StellaVisualSlam(camera['matrix'], bridge=bridge, vocabulary=vocabulary,
                           image_size=(camera['height'], camera['width']), fps=camera['fps'],
                           camera_pitch_deg=camera['pitch_deg'],
                           initialization_anchor_seconds=camera['initialization_anchor_seconds'],
                           **mapper_config)


def source_records(sources, catalog_sha, split, plan):
    """Read full or partial snapshots; preserve per-route source receipts."""
    candidates = {}
    source_camera = None
    expected = {row['route_id']: row for row in plan}
    for source in sources:
        source = Path(source)
        blob = source.read_bytes()
        manifest = json.loads(blob)
        if (manifest['schema'] != SCHEMA or manifest['catalog_sha256'] != catalog_sha
                or manifest['split'] != split or manifest['plan'] != plan
                or manifest['physics_only'] or manifest['state_fields'] != list(STATE_FIELDS)):
            raise ValueError(f'Incompatible raw flight manifest: {source}')
        camera = manifest['camera']
        # Candidate initialization options may change. Camera pixels and
        # physical calibration must agree across every source.
        raw_camera = {k: v for k, v in camera.items() if k != 'initialization_anchor_seconds'}
        if source_camera is not None and source_camera != raw_camera:
            raise ValueError('Raw flight camera calibration differs across sources')
        source_camera = raw_camera
        source_manifest_sha = hashlib.sha256(blob).hexdigest()
        for row in manifest['episodes'] + manifest['failures']:
            if 'sha256' not in row:
                continue
            planned = expected.get(row['route_id'])
            if planned is None or any(row.get(key) != value for key, value in planned.items()):
                raise ValueError(f'Raw flight provenance differs: {row.get("route_id")}')
            if (row.get('physics_qualified', True) is not True or row['collision'] is not False
                    or row['out_of_bounds'] is not False or row['truncated'] is not False
                    or not row['goal_distance_m'] < row['goal_radius_m']
                    or not row['physics_clearance_m'] >= row['required_clearance_m']
                    or min(row['altitude_range_m']) < .5 or max(row['altitude_range_m']) > 1.5):
                raise ValueError(f'Captured flight fails physics qualification: {row["route_id"]}')
            root = source.parent.resolve()
            directory = (root / row['directory']).resolve()
            if not directory.is_relative_to(root):
                raise ValueError('Raw flight path escapes its manifest directory')
            previous = candidates.get(row['route_id'])
            if previous is not None and row['sha256'] != previous[0]['sha256']:
                raise ValueError(f'Multiple different raw captures for {row["route_id"]}; choose its source')
            if previous is None:
                candidates[row['route_id']] = (row, directory, source_manifest_sha)
    return candidates, source_camera


def frame_archive(data, n, camera):
    from PIL import Image

    timestamps = data['timestamps']
    packed, offsets = data['slam_frame_jpeg_bytes'], data['slam_frame_jpeg_offsets']
    if (timestamps.shape != (n,) or timestamps.dtype != np.float64
            or not np.allclose(timestamps, np.arange(n)/camera['fps'], rtol=0, atol=1e-9)
            or packed.ndim != 1 or packed.dtype != np.uint8 or offsets.shape != (n+1,)
            or offsets.dtype != np.int64 or offsets[0] != 0 or offsets[-1] != len(packed)
            or np.any(np.diff(offsets) <= 0)):
        raise ValueError('Malformed captured camera bytes or timestamps')
    if (data['frames'].shape != (n, 224, 224, 3) or data['frames'].dtype != np.uint8
            or data['state'].shape != (n, 13) or data['state'].dtype != np.float32
            or data['actions'].shape != (n, 3) or data['actions'].dtype != np.float32
            or not np.isfinite(data['state']).all() or not np.isfinite(data['actions']).all()
            or np.any(np.abs(data['actions']) > 1.000001)):
        raise ValueError('Captured policy input and applied-control arrays differ')
    for idx, timestamp in enumerate(timestamps):
        frame_bytes = packed[offsets[idx]:offsets[idx+1]]
        with Image.open(BytesIO(frame_bytes)) as encoded:
            if encoded.format != 'JPEG' or encoded.size != (camera['width'], camera['height']):
                raise ValueError('Capture differs from the registered camera encoding')
            yield float(timestamp), np.asarray(encoded.convert('RGB'), dtype=np.uint8)


def replay_route(row, directory, source_manifest_sha, camera, bridge, vocabulary, deadline, mapper_config):
    data_path, qa_path = directory/'data.npz', directory/'qa.npz'
    if file_hash(data_path) != row['sha256'] or file_hash(qa_path) != row['qa_sha256']:
        raise ValueError(f'Raw capture checksum differs: {row["route_id"]}')
    with np.load(data_path, allow_pickle=False) as archive:
        data = {key: archive[key] for key in RAW_KEYS}
    with np.load(qa_path, allow_pickle=False) as archive:
        qa = {key: archive[key] for key in ('physics_state', 'smoothed_xy', 'attitude_setpoints')}
    n = row['n']
    if type(n) is not int or not 1 <= n <= 3000:
        raise ValueError('Invalid recorded number of control ticks')
    maps, statuses, positions, rotations, metrics, lineages, cadence = ([] for _ in range(7))
    start = None
    with make_replay_slam(SimpleNamespace(slam_size=camera['width']), bridge=bridge, vocabulary=vocabulary,
                          mapper_config=mapper_config) as slam:
        for timestamp, rgb in frame_archive(data, n, camera):
            if time.monotonic() >= deadline:
                raise RouteDeadline()
            if start is None:
                start = time.monotonic()-timestamp
            scheduled = start+timestamp
            delay = scheduled-time.monotonic()
            if delay > 0:
                time.sleep(delay)
            submitted = time.monotonic()
            response = slam.update(rgb, timestamp)
            completed = time.monotonic()
            cadence.append([(submitted-scheduled)*1000, (completed-scheduled)*1000])
            raster = response.raster
            if (raster.shape != (3, 224, 224) or raster.dtype != np.uint8 or raster.max() > 1
                    or response.status not in ('initializing', 'tracked', 'lost')
                    or (response.status != 'tracked' and raster.any())):
                raise ValueError('Candidate mapper returned an invalid raster or tracking state')
            if response.status == 'tracked' and (
                    response.position is None or response.position.shape != (3,)
                    or response.rotation is None or response.rotation.shape != (3, 3)
                    or not np.isfinite(response.position).all() or not np.isfinite(response.rotation).all()):
                raise ValueError('Tracked mapper sample lacks a finite camera pose')
            maps.append(raster.copy())
            statuses.append(response.status)
            positions.append(np.full(3, np.nan) if response.position is None else response.position)
            rotations.append(np.full((3, 3), np.nan) if response.rotation is None else response.rotation)
            metrics.append([response.inliers, response.landmarks, response.processing_ms])
            lineage = getattr(response, 'map_lineage', 0)
            lineages.append(-1 if response.status != 'tracked' or lineage is None else int(lineage))
    quality, reason = tracking_quality(statuses, metrics, row['path_length_m'], row['scenario'], n)
    data.update(slam_raster=np.stack(maps), slam_status=np.asarray(statuses, dtype='U12'))
    cadence = np.asarray(cadence, dtype=np.float64)
    qa.update(slam_metrics=np.asarray(metrics), slam_camera_position=np.asarray(positions, dtype=np.float32),
              slam_camera_rotation=np.asarray(rotations, dtype=np.float32),
              slam_map_lineage=np.asarray(lineages, dtype=np.int32), timestamps=data['timestamps'],
              slam_live_cadence_ms=cadence)
    record = {key: value for key, value in row.items()
              if key not in ('stage', 'reason', 'reasons', 'sha256', 'qa_sha256')}
    elapsed = float(data['timestamps'][-1]+cadence[-1, 1]/1000)
    record.update(quality, physics_qualified=True, tracking_failure=reason, tracking_degraded=reason is not None,
                  cadence={'target_fps': camera['fps'], 'wall_elapsed_s': elapsed,
                           'achieved_fps': n/elapsed,
                           'deadline_misses': int(np.count_nonzero(cadence[:, 1] > 1000/camera['fps'])),
                           'submission_lag_ms_p50_p95': np.percentile(cadence[:, 0], [50, 95]).tolist(),
                           'completion_lag_ms_p50_p95': np.percentile(cadence[:, 1], [50, 95]).tolist()},
                  raw_capture={'manifest_sha256': source_manifest_sha, 'data_sha256': row['sha256'],
                               'qa_sha256': row['qa_sha256']})
    return record, data, qa


def coverage(rows):
    groups = {'all': rows}
    for row in rows:
        groups.setdefault(row['scenario'], []).append(row)
    summary = {}
    for key, group in groups.items():
        controls = sum(row['n'] for row in group)
        tracked = sum(row['tracked_frames'] for row in group)
        summary[key] = {'flights': len(group), 'controls': controls, 'tracked_controls': tracked,
                        'tracked_fraction': tracked/controls if controls else None,
                        'tracking_qualified_flights': sum(row['slam_qualified'] for row in group),
                        'cold_start_flights': sum(row['cold_start_sample'] for row in group),
                        'degraded_flights': sum(row['tracking_degraded'] for row in group),
                        'deadline_misses': sum(row['cadence']['deadline_misses'] for row in group)}
    return summary


def replay(catalog, output, split, sources, *, bridge, vocabulary,
           max_routes=1, max_wall_seconds=300., route_ids=None, resume=False, loss_recovery=False):
    if not sources or max_routes < 1 or not 0 < max_wall_seconds <= 3600:
        raise ValueError('Provide raw sources and bounded replay settings')
    if not os.access(bridge, os.X_OK) or not Path(vocabulary).is_file():
        raise ValueError('Provide the candidate Stella executable and vocabulary')
    catalog_sha, routes = load_catalog(catalog)
    plan = [plan_record(route) for route in routes if route['split'] == split]
    pending_ids = {row['route_id'] for row in plan}
    if not pending_ids or (route_ids and not set(route_ids) <= pending_ids):
        raise ValueError('Replay selection must belong to the chosen catalog split')
    records, source_camera = source_records(sources, catalog_sha, split, plan)
    camera = camera_metadata(source_camera['width'])
    if {k: v for k, v in camera.items() if k != 'initialization_anchor_seconds'} != source_camera:
        raise ValueError('Candidate camera pixels or calibration differ from recorded camera')
    output = Path(output).expanduser().resolve()
    if output.is_relative_to(Path('/Volumes')):
        from .training import mounted_nas
        ancestor = output
        while not ancestor.exists():
            ancestor = ancestor.parent
        mounted_nas(ancestor)
    if (output/'manifest.json').exists() != resume:
        raise ValueError('Choose a fresh replay directory or explicitly resume')
    source_names = ('catalog_collection.py', 'catalog_replay.py', 'planner_sim.py', 'attitude_sim.py',
                    'velocity_control.py', 'sim.py', 'scene_suite.py', 'scenes.py', 'visual_slam.py')
    config = dict(schema=SCHEMA, replay_version=REPLAY_VERSION, replay_realtime=True, catalog_sha256=catalog_sha, split=split,
                  physics_only=False, capture_only=False, plan=plan, camera=camera, max_steps=3000,
                  mapper_config=LOSS_RECOVERY_CONFIG if loss_recovery else {},
                  state_fields=list(STATE_FIELDS), tracking_gate=TRACKING_GATE,
                  stella=dict(bridge_sha256=file_hash(bridge), vocabulary_sha256=file_hash(vocabulary)),
                  source_hashes={name: file_hash(Path(__file__).with_name(name)) for name in source_names})
    output.mkdir(parents=True, exist_ok=True)
    destination = output/'manifest.json'
    with (output/'.replay.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if resume:
            manifest = json.loads(destination.read_text())
            if any(manifest.get(key) != value for key, value in config.items()):
                raise ValueError('Resume replay configuration or candidate source differs')
            for prior in manifest['episodes']:
                for filename, digest in (('data.npz', 'sha256'), ('qa.npz', 'qa_sha256')):
                    if file_hash(output/prior['directory']/filename) != prior[digest]:
                        raise ValueError(f'Existing replay artifact changed: {prior["route_id"]}')
        else:
            if destination.exists():
                raise ValueError('Another replay created this output; explicitly resume')
            manifest = {**config, 'status': 'collecting', 'episodes': [], 'failures': [], 'coverage': coverage([])}
            atomic_json(destination, manifest)
        done = {row['route_id'] for row in manifest['episodes']}
        todo = [row['route_id'] for row in plan if row['route_id'] in records
                and row['route_id'] not in done and (not route_ids or row['route_id'] in route_ids)]
        deadline = time.monotonic()+max_wall_seconds
        for route_id in todo[:max_routes]:
            try:
                record, data, qa = replay_route(*records[route_id], camera, bridge, vocabulary, deadline,
                                                config['mapper_config'])
            except RouteDeadline:
                break
            with tempfile.TemporaryDirectory(prefix='.replay-', dir=output) as temp:
                staged = Path(temp)/route_id
                staged.mkdir()
                np.savez_compressed(staged/'data.npz', **data)
                np.savez_compressed(staged/'qa.npz', **qa)
                record.update(directory=route_id, sha256=file_hash(staged/'data.npz'),
                              qa_sha256=file_hash(staged/'qa.npz'))
                target = output/route_id
                if target.exists():
                    if not (target/'.catalog-replay-owned').is_file():
                        raise ValueError(f'Replay would overwrite an unrelated directory: {target}')
                    target.rename(Path(temp)/'uncommitted')
                (staged/'.catalog-replay-owned').touch()
                staged.rename(target)
            manifest['episodes'].append(record)
            manifest['coverage'] = coverage(manifest['episodes'])
            atomic_json(destination, manifest)
            print(f'{route_id}: {record["tracked_frames"]}/{record["n"]} tracked'
                  f' ({record["tracking_failure"] or "qualified"})', flush=True)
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
    parser.add_argument('--loss-recovery', action='store_true')
    parser.add_argument('--route-id', dest='route_ids', action='append')
    parser.add_argument('--max-routes', type=int, default=1)
    parser.add_argument('--max-wall-seconds', type=float, default=300.)
    manifest = replay(**vars(parser.parse_args()))
    print(json.dumps(dict(status=manifest['status'], replayed=len(manifest['episodes']),
                          planned=len(manifest['plan']))))


if __name__ == '__main__':
    main()
