"""Paired development flights with fixed weights and explicit simulator sensor masks."""
import argparse
from collections import Counter
from functools import partial
import fcntl
import json
import os
from pathlib import Path

import numpy as np
import torch

from . import dense_stella
from .attitude_collection import atomic_json, file_hash
from .catalog_collection import camera_metadata, load_catalog
from .dense_warmstart_preflight import select_cases
from .real_slam_async_flights import load_policy, mps_setup
from .real_slam_evaluation import Full60Env, REGISTRATION, SCENARIOS, _check_completed_row, fly
from .real_slam_model import PARENT_SHA256, RealSlamPolicy, load_warmstart
from .real_slam_training import SOURCE_FILES

MODES = {
    'full': 'RGB, Stella map, IMU, simulator GPS, signed velocity and GPS history',
    'stella-goal': 'RGB, Stella map, IMU, causal Stella/IMU goal XYZ and range; no simulator GPS, speed or history',
    'no-geometry': 'RGB, Stella map and IMU; all mission vector, range, GPS speed, velocity and history channels zero',
    'blank-map': 'full observations with all Stella raster channels zero',
}


def inputs(mode, state, raster):
    if mode in ('full', 'blank-map'):
        if state.shape != (19,):
            raise ValueError('Full observation must have 19 channels')
        return state, np.zeros_like(raster) if mode == 'blank-map' else raster
    if mode not in ('stella-goal', 'no-geometry') or state.shape != (13,):
        raise ValueError('Invalid geometry ablation')
    out = np.zeros(19, np.float32)
    out[3:8] = state[3:8]
    out[9:12] = state[9:12]
    if mode == 'stella-goal':
        out[:3] = state[:3]
        out[12] = state[12]
    return out, raster


@torch.inference_mode()
def flight(model, case, mode, factory, size):
    hidden = model.initial_state(1)
    device = next(model.parameters()).device
    observations = []

    def act(frame, state, raster):
        nonlocal hidden
        state, raster = inputs(mode, state, raster)
        observations.append(dict(state=state.tolist(), map_occupied=int(np.count_nonzero(raster))))
        action, hidden = model(torch.from_numpy(frame[None]).to(device), torch.from_numpy(state[None]).to(device),
                               torch.from_numpy(raster[None]).to(device), hidden)
        return action[0].cpu().numpy()

    privileged = mode in ('full', 'blank-map')
    env = Full60Env(slam_size=size, max_steps=1200 if case['scenario'] == 'baseline' else 400)
    try:
        row = fly(case, act, env=env, slam_factory=factory, guard=lambda: None, map_size=96,
                  live_goal=mode == 'stella-goal', gps_goal=privileged, goal_velocity=privileged,
                  goal_history=privileged)
    finally:
        env.close()
    for step, observation in zip(row['trace'], observations, strict=True):
        step['policy_observation'] = observation
    return row


def weights(args, config, paths):
    if args.checkpoint:
        receipt = json.loads(args.checkpoint.with_suffix('.json').read_bytes())
        if receipt['checkpoint_sha256'] != args.checkpoint_sha256:
            raise ValueError('Checkpoint receipt mismatch')
        model, identity = load_policy(args.checkpoint, args.checkpoint_sha256, receipt['epoch'])
        if (not model.goal_history or not model.dense_maps or identity['mapper_config'] != dense_stella.DENSE_CONFIG
                or identity['catalog_sha256'] != file_hash(paths['catalog']) or identity['stella'] != {
                    k+'_sha256': file_hash(paths[k]) for k in ('bridge', 'vocabulary')}):
            raise ValueError('Checkpoint requires joint dense19 inputs from this catalog and engine')
        return model, dict(stage='trained checkpoint', epoch=receipt['epoch'], checkpoint_sha256=args.checkpoint_sha256)
    if config['parent_sha256'] != PARENT_SHA256 or file_hash(paths['parent']) != PARENT_SHA256:
        raise ValueError('Require pinned Recovery96 warm start')
    model = RealSlamPolicy(map_size=96, gps_goal=True, goal_velocity=True, goal_history=True, dense_maps=True)
    load_warmstart(model, torch.load(paths['parent'], map_location='cpu', weights_only=False))
    return model.to('mps').eval(), dict(stage='warm start', epoch=0, parent_sha256=PARENT_SHA256)


def run(args):
    mps_setup()
    config = json.loads(args.config.read_bytes())
    if not all(config.get(k) is True for k in ('dense_stella', 'goal_velocity', 'goal_history')):
        raise ValueError('Require joint dense19 launch config')
    paths = {k: Path(config['inputs'][k]) for k in ('data', 'catalog', 'bridge', 'vocabulary', 'parent')}
    sha, routes = load_catalog(paths['catalog'])
    manifest = json.loads((paths['data'] / 'train/manifest.json').read_bytes())
    camera = manifest['camera']
    engines = {k+'_sha256': file_hash(paths[k]) for k in ('bridge', 'vocabulary')}
    if camera != camera_metadata(camera['width']) or manifest['stella'] != engines or manifest['catalog_sha256'] != sha:
        raise ValueError('Camera, engine or catalog differs from training archive')
    cases = select_cases(routes, args.max_routes, args.route_id, args.scenario or ['baseline'])
    model, weight_receipt = weights(args, config, paths)
    modes = args.mode or list(MODES)
    from .goal_estimator import library_sha256
    identity = dict(schema='simulator-paired-input-ablation-v1', simulator_only=True, teacher_used=False,
                    split='development', registration=REGISTRATION, **weight_receipt, model=model.metadata(),
                    catalog_sha256=sha, camera=camera, engines=engines, mapper_config=dense_stella.DENSE_CONFIG,
                    modes=MODES, source_sha256={n: file_hash(Path(__file__).with_name(n)) for n in
                    (*SOURCE_FILES, Path(__file__).name, 'goal_estimator.py', 'dense_stella.py', 'stella_anchor_pilot.py',
                     'simulator_gps.py', 'simulator_goal_velocity.py', 'simulator_goal_history.py')},
                    stella_goal_library_sha256=library_sha256() if 'stella-goal' in modes else None)
    factory = partial(dense_stella.make_profile_slam, bridge=paths['bridge'], vocabulary=paths['vocabulary'],
                      mapper_config=dense_stella.DENSE_CONFIG)
    out = args.output.resolve()
    out.mkdir(parents=True, mode=0o700, exist_ok=True)
    with (out/'ablation.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        receipt = out/'receipt.json'
        if receipt.exists() and json.loads(receipt.read_bytes()) != identity:
            raise ValueError('Different model, engine or source; use separate output')
        atomic_json(receipt, identity)
        receipt_sha = file_hash(receipt)
        outcomes = []
        for rid, case in cases:
            for mode in modes:
                path = out / f"{case['episode_id']}-{mode}.json"
                if path.exists():
                    row = json.loads(path.read_bytes())
                    if (row['mode'],row['route_id'],row['receipt_sha256']) != (mode,rid,receipt_sha):
                        raise ValueError('Mismatched saved flight')
                else:
                    row = flight(model, case, mode, factory, camera['width'])
                    row.update(mode=mode, route_id=rid, receipt_sha256=receipt_sha)
                    _check_completed_row(row, case)
                    atomic_json(path, row)
                _check_completed_row(row, case)
                item = dict(route_id=rid, mode=mode, scenario=case['scenario'], outcome=row['status'],
                            duration_s=row['trace'][-1]['post_action_privileged_diagnostic']['timestamp'],
                            flight_sha256=file_hash(path))
                outcomes.append(item)
                atomic_json(out/'results.json', dict(**weight_receipt, partial=True, paired_cases=len(cases),
                            complete_selection=len(outcomes)==len(cases)*len(modes), outcomes=outcomes,
                            counts={m:dict(Counter(x['outcome'] for x in outcomes if x['mode']==m)) for m in modes}))
                print(json.dumps(item), flush=True)


def check_openvins(validation_root):
    if validation_root is None:
        raise ValueError('OpenVINS live flights require four qualified independent validation captures and a live camera/IMU provider; recorded states are diagnostic only')
    from .openvins_goal_qualification import assess, score_validation

    result = assess(score_validation(validation_root))
    if not result['passed']:
        raise ValueError(f"OpenVINS live flight unavailable: {result['passed_routes']}/4 validation routes pass the terminal goal check")
    raise ValueError('OpenVINS validation passed, but this simulator build has no live 240 Hz camera/IMU provider for feedback-controlled flights. Use the fixed-recording diagnostic.')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--config', required=True, type=Path)
    p.add_argument('--output', required=True, type=Path)
    p.add_argument('--route-id', action='append')
    p.add_argument('--scenario', action='append', choices=SCENARIOS)
    p.add_argument('--mode', action='append', choices=(*MODES, 'openvins'))
    p.add_argument('--openvins-validation-root', type=Path)
    p.add_argument('--max-routes', type=int, choices=range(1, 6), default=3)
    p.add_argument('--checkpoint', type=Path)
    p.add_argument('--checkpoint-sha256')
    args = p.parse_args()
    if bool(args.checkpoint) != bool(args.checkpoint_sha256) or len(set(args.mode or [])) != len(args.mode or []):
        p.error('Use both checkpoint arguments and distinct modes')
    if 'openvins' in (args.mode or []):
        try:
            check_openvins(args.openvins_validation_root)
        except ValueError as exc:
            p.error(str(exc))
    os.umask(0o077)
    run(args)


if __name__ == '__main__':
    main()
