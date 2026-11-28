"""Paired autonomous Stella simulator flights on checkpoint-proven training routes."""
from __future__ import annotations

import argparse
from collections import Counter
from functools import partial
import json
from pathlib import Path

import numpy as np
import torch

from .attitude_collection import atomic_json, file_hash
from .catalog_collection import launch_conditions, load_catalog, plan_record
from .catalog_replay import LOSS_RECOVERY_CONFIG
from . import dense_stella
from .hold_collection import HoldEnv
from .real_slam_evaluation import fly
from .real_slam_model import policy_from_identity
from .velocity_training import strict_mps


def jitter_route(route):
    """Apply the registered Full60 baseline launch offsets around the catalog start."""
    if route['split'] != 'train':
        raise ValueError('Training probe accepts training layouts only')
    position, velocity, angular, yaw = launch_conditions(route)
    rng = np.random.default_rng(route['seed'])
    offset = rng.uniform(-.12, .12, 3)
    offset[2] = np.clip(offset[2], -.1, .1)
    position = position + offset
    return {**route, 'start': position[:2].tolist(), 'initialScenario': {
        **(route.get('initialScenario') or {}),
        'position_world_xyz': position.tolist(), 'velocity_world_xyz': velocity.tolist(),
        'angular_velocity_world_xyz': angular.tolist(), 'yaw': yaw + float(rng.uniform(-.2, .2))}}


class ProbeEnv(HoldEnv):
    def __init__(self, route, **kwargs):
        super().__init__(**kwargs)
        self.route_for_probe = route

    def reset_case(self, case):
        obs = self.reset_route(self.route_for_probe)
        position, velocity, angular, yaw = launch_conditions(self.route_for_probe)
        measured = np.r_[self.raw[:3], self.raw[10:16], self.raw[9]]
        if not np.allclose(measured, np.r_[position, velocity, angular, yaw], rtol=0, atol=1e-6):
            raise ValueError('Physical launch differs from requested probe start')
        return obs


def choose_routes(routes, manifest, count, route_ids):
    records = {record['route_id']: record for record in manifest['episodes']}
    choices = []
    for route in routes:
        if route['split'] != 'train' or route.get('scenario', 'baseline') != 'baseline':
            continue
        row = records.get(route['id'])
        if row is None or not row['physics_qualified'] or not row['training_eligible']:
            continue
        if any(row.get(k) != v for k, v in plan_record(route).items()):
            raise ValueError('Training catalog differs from recorded demonstration')
        choices.append(route)
    if route_ids:
        by_id = {r['id']: r for r in choices}
        if len(set(route_ids)) != len(route_ids) or not set(route_ids) <= set(by_id):
            raise ValueError('Each requested route must be distinct and present in training')
        return [by_id[r] for r in route_ids]
    selected = []
    for route in sorted(choices, key=lambda r: (r['seed'], r['id'])):
        if route['family'] not in {r['family'] for r in selected}:
            selected.append(route)
            if len(selected) == count:
                return selected
    raise ValueError('Insufficient distinct training-route families')


def probe_flight(model, route, launch, *, slam_factory, slam_size, teacher_controls, guard=lambda: None):
    if route['split'] != 'train' or launch not in ('exact', 'jitter') or model.training:
        raise ValueError('Expected an evaluation-mode model and an exact or jittered training route')
    if launch == 'jitter':
        route = jitter_route(route)
    # Allow the teacher's actual recorded duration plus 20 seconds to brake.
    limit = max(1200, teacher_controls + 400)
    device = next(model.parameters()).device
    hidden = model.initial_state(1)

    @torch.inference_mode()
    def act(frame, state, raster):
        nonlocal hidden
        action, hidden = model(torch.from_numpy(frame[None]).to(device),
                               torch.from_numpy(state[None]).to(device),
                               torch.from_numpy(raster[None]).to(device), hidden)
        return action[0].cpu().numpy()

    position, velocity, angular, yaw = launch_conditions(route)
    case = dict(episode_id=f"{route['id']}-{launch}", route_id=route['id'], split='train',
                family=route['family'], seed=route['seed'], scenario='baseline', launch=launch,
                launch_state=dict(position_world_xyz=position.tolist(), yaw=yaw,
                                  velocity_world_xyz=velocity.tolist(), angular_velocity_world_xyz=angular.tolist()),
                goal_world_xyz=[*route['goal'], 1.], max_steps=limit, teacher_controls=teacher_controls)
    with ProbeEnv(route, slam_size=slam_size, max_steps=limit) as env:
        flight = fly(case, act, env=env, slam_factory=slam_factory, guard=guard, map_size=model.map_size,
                     live_goal=model.live_goal, ground_goal=model.ground_goal, gps_goal=model.gps_goal,
                     goal_velocity=getattr(model, 'goal_velocity', False), goal_history=getattr(model, 'goal_history', False))
    positions = [s['post_action_privileged_diagnostic']['world_position'] for s in flight['trace']]
    distances = np.linalg.norm(np.asarray([position.tolist(), *positions]) - case['goal_world_xyz'], axis=1)
    flight.update(controls=len(positions), nearest_goal_m=float(distances.min()),
                  final_goal_m=float(distances[-1]), tracking_counts=dict(Counter(
                      s['tracking_status'] for s in flight['trace'])))
    return flight


def run(args):
    strict_mps()
    torch.set_num_threads(1)
    sha = file_hash(args.checkpoint)
    if sha != args.checkpoint_sha256:
        raise ValueError('Checkpoint digest mismatch')
    saved = torch.load(args.checkpoint, map_location='cpu', weights_only=False)
    identity = saved['identity']
    catalog_sha, routes = load_catalog(args.catalog)
    manifest_sha = file_hash(args.train_manifest)
    manifest = json.loads(args.train_manifest.read_text())
    stella = dict(bridge_sha256=file_hash(args.bridge), vocabulary_sha256=file_hash(args.vocabulary))
    mapper = dense_stella.verified_mapper(identity, getattr(args, 'dense_maps', None))
    if (manifest_sha != identity['manifests']['train'] or manifest['split'] != 'train'
            or manifest['camera'] != identity['camera'] or manifest['status'] != 'complete'
            or manifest['mapper_config'] != LOSS_RECOVERY_CONFIG or identity['mapper_config'] != mapper or stella != identity['stella']
            or catalog_sha != identity['catalog_sha256'] or manifest['catalog_sha256'] != catalog_sha):
        raise ValueError('Probe inputs differ from the checkpoint training contract')
    # The probe may be installed as an overlay on the frozen package.
    from . import catalog_collection
    runtime = Path(catalog_collection.__file__).parent
    source_hashes = identity['source_sha256']
    for name in ('catalog_collection.py', 'catalog_replay.py', 'hold_collection.py', 'attitude_sim.py',
                 'real_slam_evaluation.py', 'real_slam_model.py', 'recovery96_model.py', 'recovery96_env.py',
                 'visual_slam.py', 'velocity_control.py', 'velocity_model.py', 'planner_sim.py', 'scene_suite.py', 'scenes.py', 'sim.py'):
        if file_hash(runtime / name) != source_hashes[name]:
            raise ValueError(f'Frozen checkpoint source differs: {name}')
    if getattr(args, 'dense_maps', None) is not None:
        for name in dense_stella.SOURCE_FILES:
            if file_hash(runtime / name) != source_hashes[name]:
                raise ValueError(f'Dense mapper source differs: {name}')
    selected = choose_routes(routes, manifest, args.count, args.route_id)
    records = {r['route_id']: r for r in manifest['episodes']}
    model = policy_from_identity(identity)
    if saved['metadata']['model_contract'] != model.metadata()['model_contract']:
        raise ValueError('Policy model contract differs')
    model.load_state_dict(saved['model'], strict=True)
    model.to('mps').eval()
    result = dict(schema='stella-paired-train-probe-v1', simulator_only=True, teacher_used=False,
                  split='train', data_used_for_training=False, checkpoint_sha256=sha, epoch=saved['epoch'],
                  map_size=model.map_size, catalog_sha256=catalog_sha, train_manifest_sha256=manifest_sha,
                  route_ids=[r['id'] for r in selected], mapper_config=identity['mapper_config'],
                  engine_identity=stella, camera=identity['camera'], source_sha256=source_hashes,
                  probe_sha256=file_hash(__file__), flights=[], complete=False)
    if model.goal_history:
        result['goal_history_sensor'] = identity['goal_history_sensor']
    if model.goal_velocity:
        result.update(goal_sensor=identity['goal_sensor'], goal_velocity_sensor=identity['goal_velocity_sensor'])
    del saved
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open('x'):
        pass
    atomic_json(args.output, result)
    factory = partial(dense_stella.make_profile_slam, bridge=args.bridge, vocabulary=args.vocabulary,
                      mapper_config=identity['mapper_config'])
    try:
        for original in selected:
            record = records[original['id']]
            for launch in ('exact', 'jitter'):
                flight = probe_flight(model, original, launch, slam_factory=factory,
                                      slam_size=identity['camera']['width'], teacher_controls=record['n'])
                result['flights'].append(flight)
                atomic_json(args.output, result)
                print(json.dumps({k: v for k, v in flight.items() if k != 'trace'}), flush=True)
        result['complete'] = True
    except BaseException as exc:
        result['error'] = f'{type(exc).__name__}: {exc}'
        raise
    finally:
        atomic_json(args.output, result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ('checkpoint', 'catalog', 'train-manifest', 'bridge', 'vocabulary', 'output'):
        parser.add_argument('--' + arg, type=Path, required=True)
    parser.add_argument('--dense-maps', type=Path)
    parser.add_argument('--checkpoint-sha256', required=True)
    parser.add_argument('--count', type=int, choices=range(1, 5), default=2)
    parser.add_argument('--route-id', action='append')
    run(parser.parse_args())


if __name__ == '__main__':
    main()
