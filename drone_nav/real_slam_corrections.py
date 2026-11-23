"""Bounded simulator collection of on-policy interventions and matched jittered demonstrations."""
from __future__ import annotations

import argparse
import fcntl
import hashlib
from functools import partial
import json
from pathlib import Path
import tempfile
import time

import numpy as np
import torch

from .attitude_collection import atomic_json, file_hash
from .catalog_collection import (CatalogTeacher, PolicyInertialState, RouteDeadline, launch_conditions,
                                 load_catalog, physical_clearance, plan_record, reviewed_geometry, smooth_route)
from .catalog_replay import LOSS_RECOVERY_CONFIG, make_replay_slam
from .hold_collection import HOLD_CONFIG, HoldEnv, stop_action
from .memory_guard import MemoryGuard
from .real_slam_model import MODEL_CONTRACTS, RealSlamPolicy, policy_raster
from .real_slam_train_probe import choose_routes, jitter_route
from .recovery96_env import GOAL_DISTANCE_M, GOAL_HOLD_STEPS, GOAL_SPEED_M_S
from .scenes import segment_clear
from .velocity_training import strict_mps

SCHEMA = 'catalog-stella-policy-correction-v1'
DIVERGENCE = dict(cross_track_m=.24, stall_window=85, stall_progress_m=.12,
                  minimum_learner_controls=10)
SOURCE_FILES = ('real_slam_corrections.py', 'real_slam_train_probe.py', 'catalog_collection.py',
                'catalog_replay.py', 'hold_collection.py', 'real_slam_evaluation.py', 'real_slam_model.py',
                'visual_slam.py', 'recovery96_env.py', 'velocity_control.py', 'planner_sim.py',
                'scene_suite.py', 'scenes.py', 'sim.py', 'attitude_sim.py')


def divergence(path, position, progress, distance, min_steps=None):
    """Detect observed departures from the approved route or sustained lack of progress."""
    step = len(progress)-1
    if step < (DIVERGENCE['minimum_learner_controls'] if min_steps is None else min_steps):
        return None
    cross_track = float(np.linalg.norm(path-position[:2], axis=1).min())
    if cross_track > DIVERGENCE['cross_track_m']:
        return 'cross_track'
    window = DIVERGENCE['stall_window']
    if step >= window and (progress[-1]-progress[-window-1] < DIVERGENCE['stall_progress_m']
                           and distance > GOAL_DISTANCE_M):
        return 'stalled_route_progress'
    if step >= window and distance < .7 and progress[-1]-progress[-window-1] < DIVERGENCE['stall_progress_m']:
        return 'missed_stopped_goal'
    return None


def launch_for(route, launch):
    if route['split'] != 'train' or not route['trainingEligible'] or route.get('scenario', 'baseline') != 'baseline':
        raise ValueError('Correction collection requires an eligible baseline training route')
    if launch not in ('exact', 'jitter'):
        raise ValueError('Unknown launch')
    return jitter_route(route) if launch == 'jitter' else route


def verify_correction_evidence(record, route):
    path, qa_path = Path(record['path']), Path(record['qa_path'])
    launch = launch_for(route, record['launch'])
    n, start = record['n'], record['takeover_step']
    kind = record['kind']
    if (record['route_id'] != route['id'] or record['seed'] != route['seed'] or record['split'] != 'train'
            or kind not in ('jitter', 'recovery') or not GOAL_HOLD_STEPS <= n <= 3000
            or not 0 <= start <= n-GOAL_HOLD_STEPS or (start == 0) != (kind == 'jitter')
            or kind == 'jitter' and record['launch'] != 'jitter'
            or record['physics_qualified'] is not True or record['collision'] is not False
            or record['out_of_bounds'] is not False or record['truncated'] is not False):
        raise ValueError('Correction source, length, qualification or intervention differs')
    with np.load(path, allow_pickle=False) as data, np.load(qa_path, allow_pickle=False) as qa:
        stamps, mask, statuses = data['timestamps'], data['expert_mask'], data['slam_status']
        physics, holds = qa['physics_state'], qa['goal_hold_steps']
        if (mask.shape != (n,) or mask.dtype != np.bool_ or not np.array_equal(mask, np.arange(n) >= start)
                or not np.array_equal(stamps, qa['timestamps']) or not np.allclose(stamps, np.arange(n)/20, atol=1e-8, rtol=0)
                or not np.array_equal(data['actions'], qa['executed_actions'])
                or not np.array_equal(qa['learner_actions'], data['actions'][:start])
                or int(np.count_nonzero(statuses == 'tracked')) != record['tracked_frames']
                or physics.ndim != 2 or physics.shape[0] != 12*n+1 or physics.shape[1] < 16
                or not np.isfinite(physics).all() or holds.shape != (n,)
                or np.any(qa['contact']) or np.any(qa['out_of_bounds'])
                or qa['contact'].shape != (n,) or qa['out_of_bounds'].shape != (n,)):
            raise ValueError('Correction history, behavior mask or physics samples differ')
        position, velocity, angular, yaw = launch_conditions(launch)
        initial = physics[0]
        if not np.allclose(np.r_[initial[:3], initial[10:16], initial[9]], np.r_[position, velocity, angular, yaw],
                           atol=1e-6, rtol=0):
            raise ValueError('Physical initial state differs from the registered train launch')
        if not np.allclose(qa['takeover_physics_state'], physics[12*start], atol=1e-10, rtol=0):
            raise ValueError('Intervention state does not match learner history')
        post = physics[12::12]
        distance = np.linalg.norm(post[:, :3]-np.r_[route['goal'], 1.], axis=1)
        speed = np.linalg.norm(post[:, 10:12], axis=1)
        valid = (distance < GOAL_DISTANCE_M) & (speed < GOAL_SPEED_M_S)
        expected = 0
        for step, inside in enumerate(valid):
            expected = expected+1 if inside else 0
            if holds[step] != expected or (expected >= GOAL_HOLD_STEPS and step != n-1):
                raise ValueError('Stored hold differs from post-action physics')
        clearance = physical_clearance(physics, reviewed_geometry(route))
        if (expected != GOAL_HOLD_STEPS or record['goal_hold_steps'] != expected
                or clearance < route['radius'] or abs(clearance-record['physics_clearance_m']) > 1e-8
                or np.min(physics[:, 2]) < .5 or np.max(physics[:, 2]) > 1.5
                or abs(distance[-1]-record['goal_distance_m']) > 1e-8):
            raise ValueError('Flight missed the physical clearance or stopped-goal gate')
        if kind == 'recovery':
            if start < DIVERGENCE['minimum_learner_controls']:
                raise ValueError('Missing actual learner history')
            probe_path = path.parent/'autonomous.json'
            probe = json.loads(probe_path.read_text())
            _verify_probe(probe, route, record['launch'], record['parent_sha256'])
            original_path = path.parent/'autonomous-inputs.npz'
            if (probe['status'] == 'success' or file_hash(probe_path) != record['autonomous_sha256']
                    or file_hash(original_path) != probe['inputs_sha256'] or probe['takeover_step'] != start
                    or not record['prefix_native_rasters_verified'] or record['prefix_identical_native_rasters'] != start+1):
                raise ValueError('Correction lacks an independently recorded autonomous failure')
            with np.load(original_path,allow_pickle=False) as source:
                if (any(not np.array_equal(data[k][:start+1],source[k][:start+1]) for k in ('frames','state','slam_raster','slam_status','timestamps'))
                        or not np.array_equal(qa['lineage'][:start+1],source['lineage'][:start+1])
                        or not np.array_equal(qa['requested_learner_actions'],source['requested_actions'][:start])
                        or not np.array_equal(qa['executed_actions'][:start],source['executed_actions'][:start])
                        or not np.array_equal(qa['exposures'][:start+1],source['exposures'][:start+1])
                        or not np.allclose(physics[:12*start+1,:16],source['physics_state'][:12*start+1,:16],rtol=0,atol=1e-9)):
                    raise ValueError('Correction prefix differs from actual failed flight')
            actual = divergence(qa['smoothed_xy'], physics[12*start],
                                qa['route_progress_m'][:start+1], np.linalg.norm(physics[12*start, :3]-np.r_[route['goal'], 1.]))
            if record['trigger'] != actual or actual is None:
                raise ValueError('Intervention lacks a reproducible observed divergence')


def _verify_probe(probe, route, launch, parent_sha):
    launch_route = launch_for(route, launch)
    position, velocity, angular, yaw = launch_conditions(launch_route)
    launch_state = dict(position_world_xyz=position.tolist(), velocity_world_xyz=velocity.tolist(),
                        angular_velocity_world_xyz=angular.tolist(), yaw=yaw)
    if (probe['route_id'] != route['id'] or probe['seed'] != route['seed'] or probe['split'] != 'train'
            or probe['launch'] != launch or probe['launch_state'] != launch_state
            or probe['checkpoint_sha256'] != parent_sha or probe['status'] not in ('success','collision','exit','timeout')
            or not 0 < len(probe['trace']) <= probe['max_steps']):
        raise ValueError('Wrong autonomous flight evidence')
    for i, sample in enumerate(probe['trace']):
        d = sample['post_action_privileged_diagnostic']
        if (sample['step'] != i or not np.isclose(sample['timestamp'], i/20, rtol=0, atol=1e-7)
                or not np.isfinite(sample['action']).all() or len(sample['action']) != 3
                or not np.isfinite(d['world_position']).all()
                or (i < len(probe['trace'])-1 and (d['success'] or d['collision']))):
            raise ValueError('Malformed autonomous flight trace')
    if ((probe['status']=='success') != d['success'] or (probe['status']=='collision') != d['collision']
            or (probe['status']=='timeout' and len(probe['trace']) != probe['max_steps'])):
        raise ValueError('Autonomous terminal evidence differs')


@torch.inference_mode()
def collect_flight(route, *, kind, launch, model, factory, camera, guard, max_steps, original=None):
    scene = reviewed_geometry(route)
    path = smooth_route(route, scene)
    launch_route = launch_for(route, launch)
    device = next(model.parameters()).device
    hidden = model.initial_state(1)
    frames, maps, states, statuses, stamps, actions, learner = ([] for _ in range(7))
    holds, contacts, exits, progress, lag = ([] for _ in range(5))
    start = 0 if kind == 'jitter' else None
    trigger = 'jittered_expert_launch' if start == 0 else None
    stop_heading = None
    exposures, lineages, prefix_map_equal, probe_trace = [], [], [], []
    if original is not None:
        start = int(original['takeover_step'])
        trigger = str(original['trigger'])
    with HoldEnv(slam_size=camera['width'], max_steps=max_steps) as env:
        obs = env.reset_route(launch_route)
        inertial = PolicyInertialState(env)
        teacher = CatalogTeacher(env, path)
        traces = [env.raw[None, :].copy()]
        with factory(env) as slam:
            begin = time.monotonic()
            for i in range(max_steps):
                guard()
                stamp = float(obs['timestamp'])
                if obs['frame_timestamp'] != stamp or not np.isclose(stamp, i/20, atol=1e-8, rtol=0):
                    raise ValueError('Control and camera timestamps disagree')
                target_time = begin+stamp
                time.sleep(max(0., target_time-time.monotonic()))
                submitted = time.monotonic()
                vision = slam.update(env.slam_frame, stamp)
                lag.append([submitted-target_time, time.monotonic()-target_time])
                state = inertial.update(obs)
                target = teacher.action()
                progress.append(float(teacher.arc[teacher.progress]))
                distance = float(np.linalg.norm(env.raw[:3]-env.goal))
                if kind == 'autonomous' and start is None:
                    trigger = divergence(path, env.raw, progress, distance)
                    if trigger:
                        start = i
                if kind == 'autonomous':
                    predicted, hidden = model(torch.from_numpy(obs['frame'][None]).to(device),
                                              torch.from_numpy(state[None]).to(device),
                                              torch.from_numpy(policy_raster(vision.raster, 96)[None]).to(device), hidden)
                    action = predicted[0].cpu().numpy()
                elif original is not None and i < start:
                    action = original['requested_actions'][i]
                else:
                    if stop_heading is None and distance <= .55 and segment_clear(env.raw[:2], scene.goal, scene, route['radius']+.06):
                        stop_heading = float(env.raw[9])
                    action = target if stop_heading is None else stop_action(env, stop_heading)
                if action.shape != (3,) or not np.isfinite(action).all() or np.max(np.abs(action)) > 1.000001:
                    raise ValueError('Invalid behavior action')
                exposures.append(hashlib.sha256(env.slam_frame.tobytes()).digest())
                lineages.append(vision.map_lineage)
                if original is not None and i <= start:
                    original_state = original['physics_state'][12*i]
                    if (not np.allclose(env.raw[:16], original_state[:16], rtol=0, atol=1e-9)
                            or exposures[-1] != original['exposures'][i].tobytes()
                            or not np.array_equal(obs['frame'], original['frames'][i])
                            or not np.array_equal(state, original['state'][i])):
                        raise ValueError(f'Actual learner physics or sensor replay differs at control {i}')
                    equal = (vision.status == original['slam_status'][i]
                                 and vision.map_lineage == original['lineage'][i]
                                 and np.array_equal(vision.raster, original['slam_raster'][i]))
                    prefix_map_equal.append(equal)
                frames.append(obs['frame'].copy())
                maps.append(vision.raster.copy())
                states.append(state)
                statuses.append(vision.status)
                stamps.append(stamp)
                result, trace = env.step_physics_trace(action)
                obs, _, done, truncated, info = result
                executed = np.asarray(info['applied_action'], np.float32)
                actions.append(executed)
                if kind == 'autonomous' or i < start:
                    learner.append(np.asarray(action,np.float32).copy())
                if kind == 'autonomous':
                    probe_trace.append(dict(step=i, timestamp=stamp, tracking_status=vision.status,
                                            action=action.tolist(), post_action_privileged_diagnostic=dict(
                                                world_position=env.raw[:3].tolist(), success=info['success'],
                                                collision=info['collision'], goal_hold_steps=info['goal_hold_steps'])))
                traces.append(trace[1:])
                holds.append(info['goal_hold_steps'])
                contacts.append(info['collision'])
                exits.append(info['out_of_bounds'])
                if done or truncated:
                    break
    n = len(actions)
    physics = np.concatenate(traces)
    clearance = physical_clearance(physics, scene)
    row = dict(**plan_record(route), kind=kind, launch=launch, n=n, takeover_step=start, trigger=trigger,
               goal_distance_m=info['distance'], goal_hold_steps=holds[-1], collision=bool(any(contacts)),
               out_of_bounds=bool(any(exits)), truncated=bool(truncated), achieved_fps=n/(time.monotonic()-begin),
               physics_clearance_m=clearance, required_clearance_m=route['radius'],
               tracked_frames=statuses.count('tracked'))
    if kind == 'autonomous':
        position, velocity, angular, yaw = launch_conditions(launch_route)
        row.update(max_steps=max_steps,status=('collision' if row['collision'] else 'exit' if row['out_of_bounds']
                                               else 'success' if info['success'] else 'timeout'),
                   trace=probe_trace, launch_state=dict(position_world_xyz=position.tolist(),
                   velocity_world_xyz=velocity.tolist(),angular_velocity_world_xyz=angular.tolist(),yaw=yaw))
        return row, dict(frames=np.stack(frames), slam_raster=np.stack(maps), state=np.stack(states),
                         slam_status=np.asarray(statuses), lineage=np.asarray(lineages), requested_actions=np.stack(learner),
                         executed_actions=np.stack(actions), timestamps=np.asarray(stamps),
                         physics_state=physics, exposures=np.array([list(value) for value in exposures],np.uint8),
                         takeover_step=(-1 if start is None else start), trigger=trigger if trigger else ''), None
    if original is not None:
        row.update(prefix_identical_native_rasters=int(np.count_nonzero(prefix_map_equal)),
                   prefix_replayed_camera_and_physics=True,
                   prefix_native_rasters_verified=all(prefix_map_equal))
    passed = (start is not None and done and info['success'] and not row['collision'] and not row['out_of_bounds']
              and not truncated and clearance >= route['radius'] and physics[:, 2].min() >= .5 and physics[:, 2].max() <= 1.5)
    # Preserve the exact learned-prefix inputs. The suffix mapper was warmed
    # independently from the identical original 448px exposures on this branch.
    # Qualify only when its full prefix was bit-identical to the original.
    if original is not None and not all(prefix_map_equal):
        row['reason'] = 'native_mapper_prefix_not_bit_identical'
        passed = False
    row['physics_qualified'] = bool(passed)
    if not passed:
        return row, None, None
    data = dict(frames=np.stack(frames), state=np.stack(states), slam_raster=np.stack(maps),
                timestamps=np.asarray(stamps), actions=np.stack(actions), slam_status=np.asarray(statuses),
                expert_mask=np.arange(n)>=start)
    qa = dict(physics_state=physics, smoothed_xy=path, route_progress_m=np.asarray(progress),
              executed_actions=data['actions'], learner_actions=data['actions'][:start],
              requested_learner_actions=np.asarray(learner,np.float32).reshape(-1,3),
              exposures=np.array([list(v) for v in exposures],np.uint8), lineage=np.asarray(lineages),
              contact=np.asarray(contacts), out_of_bounds=np.asarray(exits), timestamps=data['timestamps'],
              goal_hold_steps=np.asarray(holds,np.int16), takeover_physics_state=physics[12*start].copy(),
              mapper_wall_lag_s=np.asarray(lag))
    return row, data, qa


def collect(args):
    strict_mps()
    torch.set_num_threads(1)
    if (not 1 <= args.max_routes <= 40 or not 5 <= args.max_wall_seconds <= 14400
            or args.kind == 'jitter' and args.launch != 'jitter'):
        raise ValueError('Invalid correction selection or budget')
    catalog_sha, routes = load_catalog(args.catalog)
    sha = file_hash(args.checkpoint)
    if sha != args.checkpoint_sha256:
        raise ValueError('Checkpoint digest differs from requested parent')
    saved = torch.load(args.checkpoint, map_location='cpu', weights_only=False)
    ident = saved['identity']
    manifest_path = args.train_manifest or args.catalog.parent/'collection'/'train'/'manifest.json'
    base = json.loads(manifest_path.read_text())
    stella = dict(bridge_sha256=file_hash(args.bridge), vocabulary_sha256=file_hash(args.vocabulary))
    source_hashes = {name: file_hash(Path(__file__).with_name(name)) for name in SOURCE_FILES}
    if (saved['trained'] is not True or ident['model_contract'] != MODEL_CONTRACTS[96] or ident['map_size'] != 96
            or ident['catalog_sha256'] != catalog_sha or ident['mapper_config'] != LOSS_RECOVERY_CONFIG
            or ident['stella'] != stella or file_hash(manifest_path) != ident['manifests']['train']
            or base['catalog_sha256'] != catalog_sha or base['split'] != 'train' or base['status'] != 'complete'
            or base['camera'] != ident['camera']
            or any(ident['source_sha256'].get(name) != source_hashes[name] for name in SOURCE_FILES[2:])):
        raise ValueError('Checkpoint training provenance differs from simulator, mapper or train corpus')
    selected = choose_routes(routes, base, args.count, args.route_id)
    for route in selected:
        launch_for(route, args.launch)
    sizes = {r['route_id']: r['n'] for r in base['episodes']}
    model = RealSlamPolicy(map_size=96)
    model.load_state_dict(saved['model'], strict=True)
    model.to('mps').eval()
    epoch = saved['epoch']
    del saved
    factory = partial(make_replay_slam, bridge=args.bridge, vocabulary=args.vocabulary,
                      mapper_config=LOSS_RECOVERY_CONFIG)
    camera = base['camera']
    config = dict(schema=SCHEMA, kind=args.kind, split='train', launch=args.launch, map_size=96,
                  train_manifest_sha256=ident['manifests']['train'], parent_sha256=sha, epoch=epoch,
                  catalog_sha256=catalog_sha, plan=[plan_record(r) for r in selected], camera=camera,
                  stella=stella, source_sha256=source_hashes, mapper_config=LOSS_RECOVERY_CONFIG,
                  goal_hold=HOLD_CONFIG, divergence=DIVERGENCE, simulator_only=True)
    root = args.output.resolve()
    root.mkdir(parents=True, exist_ok=True)
    path = root/'manifest.json'
    memory = MemoryGuard()
    deadline = time.monotonic()+args.max_wall_seconds

    def guard():
        if time.monotonic() >= deadline:
            raise RouteDeadline()
        memory.check()

    with (root/'.collect.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if args.resume:
            manifest = json.loads(path.read_text())
            if any(manifest.get(k) != v for k, v in config.items()):
                raise ValueError('Correction resume identity differs')
        else:
            if any(p.name != '.collect.lock' for p in root.iterdir()):
                raise ValueError('Use a fresh correction output or resume')
            manifest = {**config, 'episodes': [], 'skipped': [], 'failures': [], 'status':'collecting'}
            atomic_json(path, manifest)
        done = {r['route_id'] for key in ('episodes','skipped','failures') for r in manifest[key]}
        for route in [r for r in selected if r['id'] not in done][:args.max_routes]:
            route_id = route['id']
            directory = root/route_id
            print(f'{args.kind} {route_id} start', flush=True)
            # A completed flight receipt is the atomic commit. An interruption
            # after file publication but before manifest update is recoverable.
            if (directory/'receipt.json').exists():
                receipt = json.loads((directory/'receipt.json').read_text())
                if receipt['row']['parent_sha256'] != sha or receipt['row']['route_id'] != route_id:
                    raise ValueError('Orphan receipt does not match plan')
                if receipt['group'] == 'episodes':
                    for name, key in [('data.npz','sha256'),('qa.npz','qa_sha256')]:
                        if file_hash(directory/name) != receipt['row'][key]:
                            raise ValueError('Orphan flight payload differs')
            else:
                directory.mkdir(exist_ok=True)
                probe_path = directory/'autonomous.json'
                probe = None
                try:
                    if args.kind == 'recovery':
                        original_path = directory/'autonomous-inputs.npz'
                        if probe_path.exists():
                            probe = json.loads(probe_path.read_text())
                            if file_hash(original_path) != probe['inputs_sha256']:
                                raise ValueError('Actual learner source arrays changed')
                        else:
                            probe, captured, _ = collect_flight(route,kind='autonomous',launch=args.launch,model=model,
                                factory=factory,camera=camera,guard=guard,max_steps=max(1200,sizes[route_id]+400))
                            probe.update(checkpoint_sha256=sha)
                            _verify_probe(probe, route, args.launch, sha)
                            with tempfile.TemporaryDirectory(dir=directory) as tmp:
                                temp = Path(tmp)/'autonomous-inputs.npz'
                                np.savez_compressed(temp,**captured)
                                del captured
                                temp.replace(original_path)
                            probe['inputs_sha256']=file_hash(original_path)
                            atomic_json(probe_path, probe)
                        _verify_probe(probe, route, args.launch, sha)
                    if probe is not None and probe['status'] != 'success' and probe['takeover_step'] is None:
                        group = 'skipped'
                        row = {**plan_record(route), 'kind':args.kind,'launch':args.launch,'reason':'no_observed_early_divergence'}
                    elif probe is not None and probe['status'] == 'success':
                        group = 'skipped'
                        row = {**plan_record(route), 'kind':args.kind,'launch':args.launch,'reason':'autonomous_success'}
                    else:
                        original = None
                        if probe:
                            with np.load(original_path,allow_pickle=False) as archive:
                                # Keep only the exact prefix plus handoff reference.
                                cutoff = probe['takeover_step']+1
                                original = {k:(archive[k][:12*cutoff+1] if k=='physics_state' else
                                               archive[k] if k in ('takeover_step','trigger') else archive[k][:cutoff].copy())
                                            for k in archive.files}
                        row, data, qa = collect_flight(route,kind=args.kind, launch=args.launch,model=model,factory=factory,
                                                      camera=camera,guard=guard,original=original,
                                                      max_steps=min(3000,max(1200,sizes[route_id]+600)))
                        del original
                        group = 'episodes' if row['physics_qualified'] else 'failures'
                        if row['takeover_step'] is None and row['goal_hold_steps'] == GOAL_HOLD_STEPS:
                            group = 'skipped'
                            row['reason'] = 'second_learner_flight_succeeded'
                        if probe is not None:
                            row.update(autonomous_sha256=file_hash(probe_path), autonomous_outcome=probe['status'])
                        if data is not None:
                            row.update(directory=route_id,parent_sha256=sha)
                            with tempfile.TemporaryDirectory(dir=directory) as tmp:
                                stage = Path(tmp)
                                np.savez_compressed(stage/'data.npz', **data)
                                np.savez_compressed(stage/'qa.npz', **qa)
                                del data, qa
                                for name, key in [('data.npz','sha256'),('qa.npz','qa_sha256')]:
                                    (stage/name).replace(directory/name)
                                    row[key] = file_hash(directory/name)
                            verify_correction_evidence({**row,'path':directory/'data.npz','qa_path':directory/'qa.npz'}, route)
                    if probe is not None:
                        row.update(autonomous_sha256=file_hash(probe_path), autonomous_outcome=probe['status'])
                    row['parent_sha256'] = sha
                    receipt = dict(group=group,row=row)
                    atomic_json(directory/'receipt.json', receipt)
                except RouteDeadline:
                    break
            manifest[receipt['group']].append(receipt['row'])
            atomic_json(path, manifest)
            print(f'{route_id} {receipt["group"]} {receipt["row"].get("n",0)} controls',flush=True)
        if sum(len(manifest[k]) for k in ('episodes','skipped','failures')) == len(selected):
            manifest['status'] = 'complete'
        atomic_json(path, manifest)
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ('catalog','checkpoint','vocabulary','bridge','output'):
        parser.add_argument('--'+arg, type=Path,required=True)
    parser.add_argument('--train-manifest', type=Path)
    parser.add_argument('--checkpoint-sha256', required=True)
    parser.add_argument('--kind', choices=('jitter','recovery'), required=True)
    parser.add_argument('--launch', choices=('exact','jitter'), default='jitter')
    parser.add_argument('--route-id',action='append')
    parser.add_argument('--count',type=int, default=8)
    parser.add_argument('--max-routes',type=int, default=8)
    parser.add_argument('--max-wall-seconds', type=int,default=3600)
    parser.add_argument('--resume',action='store_true')
    result = collect(parser.parse_args())
    print(json.dumps({k:len(result[k]) for k in ('episodes','skipped','failures')}), flush=True)


if __name__ == '__main__':
    main()
