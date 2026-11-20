"""Simulator-only verified replay and physical stopped-goal teacher extension."""
from __future__ import annotations

import argparse
import fcntl
import json
from pathlib import Path
import tempfile
import time

import numpy as np

from .attitude_collection import atomic_json, file_hash
from .attitude_sim import wrapped
from .catalog_collection import (SPLITS, STATE_FIELDS, CatalogVelocityEnv, PolicyInertialState, RouteDeadline, camera_metadata,
                                 load_catalog, physical_clearance, plan_record, reviewed_geometry)
from .catalog_replay import RAW_KEYS, source_records
from .recovery96_env import GOAL_DISTANCE_M, GOAL_HOLD_STEPS, GOAL_SPEED_M_S, RecoveryEnv
from .scenes import segment_clear
from .velocity_control import normalized_velocity_action, world_to_heading

SCHEMA = 'catalog-stella-goalhold-velocity-v2'
HOLD_CONFIG = {'goal_radius_m': GOAL_DISTANCE_M, 'horizontal_speed_m_s': GOAL_SPEED_M_S,
               'consecutive_controls': GOAL_HOLD_STEPS}
EXTENSION_LIMIT = 160


class HoldEnv(CatalogVelocityEnv):
    step = RecoveryEnv.step
    _goal_capture = RecoveryEnv._goal_capture

    def reset_route(self, route):
        self._goal_hold_steps = 0
        self.reuse_recorded_camera = False
        return super().reset_route(route)

    def _camera(self):
        if self.reuse_recorded_camera:
            self._frame_timestamp = self._ticks*self.dt
            return self._frame
        return super()._camera()


def verify_hold(data, qa, row):
    n = row['n']
    goal_hold = qa['goal_hold_steps']
    distance = qa['goal_distance_m']
    speed = qa['horizontal_speed_m_s']
    physics = qa['physics_state']
    if (type(n) is not int or n < GOAL_HOLD_STEPS
            or n != row['old_prefix_controls']+row['extension_controls']
            or goal_hold.shape != (n,) or goal_hold.dtype != np.int16
            or distance.shape != (n,) or speed.shape != (n,)
            or not np.isfinite(distance).all() or not np.isfinite(speed).all()
            or goal_hold[-1] != GOAL_HOLD_STEPS or row['goal_hold_steps'] != GOAL_HOLD_STEPS
            or not np.array_equal(goal_hold[-GOAL_HOLD_STEPS:], np.arange(1, GOAL_HOLD_STEPS+1))
            or not np.all(distance[-GOAL_HOLD_STEPS:] < GOAL_DISTANCE_M)
            or not np.all(speed[-GOAL_HOLD_STEPS:] < GOAL_SPEED_M_S)
            or row['terminal_hold_max_distance_m'] != float(distance[-GOAL_HOLD_STEPS:].max())
            or row['terminal_hold_max_speed_m_s'] != float(speed[-GOAL_HOLD_STEPS:].max())
            or row.get('physics_qualified') is not True
            or row.get('collision') is not False or row.get('out_of_bounds') is not False
            or not np.array_equal(data['timestamps'], qa['timestamps'])
            or physics.ndim != 2 or physics.shape[0] != 12*n+1 or physics.shape[1] < 13
            or not np.isfinite(physics[:, :13]).all()
            or not np.allclose(speed, np.linalg.norm(physics[12::12, 10:12], axis=1), rtol=0, atol=1e-10)
            or not np.allclose(distance, np.linalg.norm(physics[12::12, :3]-np.r_[qa['smoothed_xy'][-1], 1.], axis=1),
                               rtol=0, atol=1e-10)):
        raise ValueError('Stopped-goal flight evidence differs from its hold contract')


def stop_action(env, goal_heading):
    delta = env.goal[:2]-env.raw[:2]
    desired = 1.55*delta-.30*env.raw[10:12]
    desired *= min(1., .24/max(float(np.linalg.norm(desired)), 1e-9))
    yaw_rate = float(np.clip(1.5*wrapped(goal_heading-env.raw[9]), -.8, .8))
    return normalized_velocity_action(np.r_[world_to_heading(desired, env.raw[9]), yaw_rate])


def physical_hold(route, previous, directory, manifest_hash, *, slam_size, deadline):
    data_path, qa_path = directory/'data.npz', directory/'qa.npz'
    if file_hash(data_path) != previous['sha256'] or file_hash(qa_path) != previous['qa_sha256']:
        raise ValueError('Original raw flight checksum differs')
    with np.load(data_path, allow_pickle=False) as archive:
        data = {key: archive[key] for key in RAW_KEYS}
    with np.load(qa_path, allow_pickle=False) as archive:
        original_trace = archive['physics_state']
        path = archive['smoothed_xy']
    original_n = previous['n']
    if (data['actions'].shape != (original_n, 3) or data['state'].shape != (original_n, 13)
            or original_trace.shape[0] != 12*original_n+1
            or not np.allclose(data['timestamps'], np.arange(original_n)/20, rtol=0, atol=1e-9)):
        raise ValueError('Original capture prefix differs from registered 20/240 Hz cadence')
    scene = reviewed_geometry(route)
    prefix = original_n
    for index in range(max(1, original_n-80), original_n):
        raw = original_trace[12*index]
        if (np.linalg.norm(np.r_[scene.goal, 1.]-raw[:3]) <= .55
                and segment_clear(raw[:2], scene.goal, scene, route['radius']+.06)):
            prefix = index
            break
    commands, stamps, states, images = [], [], [], []
    offsets = data['slam_frame_jpeg_offsets'][:prefix+1].tolist()
    jpeg = bytearray(data['slam_frame_jpeg_bytes'][:offsets[-1]].tobytes())
    traces, attitude, distances, speeds, holds = [], [], [], [], []
    max_prefix_delta = 0.
    with HoldEnv(max_steps=prefix+EXTENSION_LIMIT, slam_size=slam_size) as env:
        obs = env.reset_route(route)
        sensor = PolicyInertialState(env)
        traces.append(env.raw[None, :].copy())
        for index in range(prefix+EXTENSION_LIMIT):
            if time.monotonic() >= deadline:
                raise RouteDeadline()
            stamp = float(obs['timestamp'])
            if obs['frame_timestamp'] != stamp or not np.isclose(stamp, index/20, atol=1e-9, rtol=0):
                raise ValueError('Camera and control clocks differ')
            state = sensor.update(obs)
            if index < prefix:
                env.reuse_recorded_camera = index+1 < prefix
                action = data['actions'][index]
                if not np.array_equal(state, data['state'][index]):
                    raise ValueError('Original causal IMU stream failed deterministic replay')
            else:
                if index == prefix:
                    goal_heading = float(env.raw[9])
                    handoff_distance = float(np.linalg.norm(env.goal-env.raw[:3]))
                    handoff_speed = float(np.linalg.norm(env.raw[10:12]))
                action = stop_action(env, goal_heading)
                images.append(obs['frame'].copy())
                states.append(state)
                stamps.append(stamp)
                jpeg.extend(env.slam_frame_jpeg)
                offsets.append(len(jpeg))
            result, trace = env.step_physics_trace(action)
            obs, _, terminated, truncated, info = result
            if index < prefix:
                expected = original_trace[12*index:12*(index+1)+1]
                delta = float(np.max(np.abs(trace[:, :16]-expected[:, :16]))) if trace.shape == expected.shape else float('inf')
                max_prefix_delta = max(max_prefix_delta, delta)
                if not np.isfinite(delta) or delta > 1e-9:
                    raise ValueError(f'Original 240 Hz physics diverged at control {index}: {delta:.6g}')
            else:
                commands.append(info['applied_action'])
            traces.append(trace[1:])
            attitude.extend(info['attitude_commands'])
            distances.append(info['distance'])
            speeds.append(info['horizontal_speed'])
            holds.append(info['goal_hold_steps'])
            if terminated or truncated:
                break
        physics_state = np.concatenate(traces)
        clearance = physical_clearance(physics_state, env.scene)
    if not commands or not info['success'] or info['collision'] or info['out_of_bounds'] or truncated:
        raise ValueError('Flight did not physically brake and hold the reviewed goal')
    if clearance < route['radius'] or physics_state[:, 2].min() < .5 or physics_state[:, 2].max() > 1.5:
        raise ValueError('Physically replayed flight lost approved clearance')
    n = prefix+len(commands)
    data.update(frames=np.concatenate((data['frames'][:prefix], np.stack(images))),
                state=np.concatenate((data['state'][:prefix], np.stack(states))),
                timestamps=np.r_[data['timestamps'][:prefix], stamps],
                actions=np.concatenate((data['actions'][:prefix], np.asarray(commands, dtype=np.float32))),
                slam_frame_jpeg_bytes=np.frombuffer(jpeg, dtype=np.uint8),
                slam_frame_jpeg_offsets=np.asarray(offsets, dtype=np.int64))
    qa = dict(physics_state=physics_state, smoothed_xy=path,
              attitude_setpoints=np.asarray(attitude, dtype=np.float32), timestamps=data['timestamps'],
              goal_hold_steps=np.asarray(holds, dtype=np.int16), goal_distance_m=np.asarray(distances, dtype=np.float64),
              horizontal_speed_m_s=np.asarray(speeds, dtype=np.float64))
    row = {**plan_record(route), 'n': n, 'old_prefix_controls': prefix, 'extension_controls': len(commands),
           'original_controls': original_n, 'anticipatory_braking': prefix < original_n,
           'braking_start_distance_m': handoff_distance, 'braking_start_speed_m_s': handoff_speed,
           'goal_hold_steps': holds[-1], 'terminal_hold_max_distance_m': max(distances[-GOAL_HOLD_STEPS:]),
           'terminal_hold_max_speed_m_s': max(speeds[-GOAL_HOLD_STEPS:]),
           'goal_distance_m': distances[-1], 'goal_radius_m': GOAL_DISTANCE_M,
           'physics_clearance_m': clearance, 'required_clearance_m': route['radius'],
           'altitude_range_m': [float(physics_state[:, 2].min()), float(physics_state[:, 2].max())],
           'path_length_m': previous['path_length_m'], 'collision': False, 'out_of_bounds': False,
           'truncated': False, 'physics_qualified': True, 'max_prefix_physics_delta': max_prefix_delta,
           'original_capture': {'manifest_sha256': manifest_hash, 'data_sha256': previous['sha256'],
                                'qa_sha256': previous['qa_sha256']}}
    verify_hold(data, qa, row)
    return row, data, qa


def collect(catalog, output, split, sources, *, route_ids=None, max_routes=1, max_wall_seconds=300., resume=False):
    catalog_sha, all_routes = load_catalog(catalog)
    routes = [route for route in all_routes if route['split'] == split]
    plan = [plan_record(route) for route in routes]
    if (not sources or not routes or max_routes < 1 or not 0 < max_wall_seconds <= 3600
            or (route_ids and not set(route_ids) <= {route['id'] for route in routes})):
        raise ValueError('Provide original capture sources and bounded hold selection')
    # An inventory spanning splits is valid input; use only matching manifests.
    sources = [source for source in sources if json.loads(Path(source).read_text())['split'] == split]
    records, old_camera = source_records(sources, catalog_sha, split, plan)
    if set(records) != {route['id'] for route in routes}:
        raise ValueError('Original raw source manifest inventory does not cover this split exactly')
    camera = camera_metadata(old_camera['width'])
    if {k: v for k, v in camera.items() if k != 'initialization_anchor_seconds'} != old_camera:
        raise ValueError('Continuation camera differs from recorded source calibration')
    output = Path(output).resolve()
    if output.exists() != resume:
        raise ValueError('Use a fresh hold output or explicitly resume')
    output.mkdir(parents=True, exist_ok=resume)
    manifest_path = output/'manifest.json'
    files = ('hold_collection.py', 'catalog_collection.py', 'catalog_replay.py', 'recovery96_env.py',
             'velocity_control.py', 'planner_sim.py', 'attitude_sim.py', 'scene_suite.py', 'scenes.py', 'sim.py')
    config = dict(schema=SCHEMA, split=split, catalog_sha256=catalog_sha, camera=camera, plan=plan,
                  capture_only=True, physics_only=False, state_fields=list(STATE_FIELDS), goal_hold=HOLD_CONFIG,
                  max_steps=3000, source_hashes={file: file_hash(Path(__file__).with_name(file)) for file in files})
    with (output/'.hold.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if resume:
            manifest = json.loads(manifest_path.read_text())
            if any(manifest.get(key) != value for key, value in config.items()):
                raise ValueError('Hold capture configuration changed')
        else:
            manifest = {**config, 'episodes': [], 'failures': [], 'status': 'collecting'}
            atomic_json(manifest_path, manifest)
        done = {row['route_id'] for row in manifest['episodes']+manifest['failures']}
        pending = [r for r in routes if r['id'] not in done and (not route_ids or r['id'] in route_ids)]
        deadline = time.monotonic()+max_wall_seconds
        for route in pending[:max_routes]:
            route_id = route['id']
            try:
                row, data, qa = physical_hold(route, *records[route_id], slam_size=camera['width'], deadline=deadline)
            except RouteDeadline:
                break
            except (ValueError, RuntimeError) as exc:
                manifest['failures'].append({**plan_record(route), 'physics_qualified': False, 'reason': str(exc)})
                print(f'{route_id}: {exc}', flush=True)
            else:
                with tempfile.TemporaryDirectory(prefix='.hold-stage-', dir=output) as tmp:
                    stage = Path(tmp)/route_id
                    stage.mkdir()
                    np.savez_compressed(stage/'data.npz', **data)
                    np.savez_compressed(stage/'qa.npz', **qa)
                    row.update(directory=route_id, sha256=file_hash(stage/'data.npz'), qa_sha256=file_hash(stage/'qa.npz'))
                    stage.rename(output/route_id)
                manifest['episodes'].append(row)
                print(f'{route_id}: hold (prefix {row["old_prefix_controls"]}, extension {row["extension_controls"]})', flush=True)
            atomic_json(manifest_path, manifest)
        manifest['status'] = ('complete' if len(manifest['episodes'])+len(manifest['failures']) == len(routes) else 'collecting')
        atomic_json(manifest_path, manifest)
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--catalog', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--split', choices=SPLITS, required=True)
    parser.add_argument('--source', dest='sources', type=Path, required=True, action='append')
    parser.add_argument('--route-id', dest='route_ids', action='append')
    parser.add_argument('--max-routes', type=int, default=1)
    parser.add_argument('--max-wall-seconds', type=float, default=300.)
    parser.add_argument('--resume', action='store_true')
    manifest = collect(**vars(parser.parse_args()))
    print(json.dumps(dict(episodes=len(manifest['episodes']), failures=len(manifest['failures']), status=manifest['status'])))


if __name__ == '__main__':
    main()
