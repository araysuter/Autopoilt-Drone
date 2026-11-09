"""Registered simulator-only development flights for LeViT sweep comparisons.

These are repeatedly observed development layouts, never held-out test results.
A recovery composite requires a complete, successful expert preflight from the
same evaluator/environment source and the exact registered recovery plan.
"""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path
import time
import numpy as np
from .attitude_contract import CONTRACT
from .attitude_collection import atomic_json, file_hash, source_identity
from .scene_suite import DIVERSE_FAMILIES

VERSION = 'levit-sweep-development-nav20-recovery60-v1'
PERTURBATIONS = ('low-altitude', 'lateral-velocity', 'heading-overshoot')
MAX_STEPS = 1200


def registered_plan(suite='all'):
    if suite not in ('nav', 'recovery', 'all'):
        raise ValueError('Unknown suite')
    nav = [dict(case_id=f'nav-{i:02d}', suite='nav', family=f, seed=1300000+i,
                perturbation=None) for i, f in enumerate(DIVERSE_FAMILIES)]
    recovery = [dict(case_id=f'recovery-{i:02d}-{j}', suite='recovery', family=f,
                     seed=1600000+i*3+j, perturbation=p)
                for i, f in enumerate(DIVERSE_FAMILIES) for j, p in enumerate(PERTURBATIONS)]
    return nav if suite == 'nav' else recovery if suite == 'recovery' else nav+recovery


def evaluator_identity():
    return {**source_identity(), 'levit_sweep_evaluate.py': file_hash(__file__),
            'levit_control_model.py': file_hash(Path(__file__).with_name('levit_control_model.py'))}


def score_outcome(info):
    # Collision wins if simultaneous proximity to goal is reported.
    if info.get('collision'):
        return 'collision', 0
    if info.get('out_of_bounds'):
        return 'exit', 10
    if info.get('success'):
        return 'success', 100
    return 'timeout', 5


def summarize(records, suite='all'):
    plan = registered_plan(suite)
    expected = {r['case_id']: r for r in plan}
    seen = {}
    for row in records:
        key = row['case_id']
        if key in seen or key not in expected or any(row[k] != expected[key][k] for k in expected[key]):
            raise ValueError('Duplicate, unknown, or mismatched registered case')
        seen[key] = row
    complete = len(seen) == len(plan) and all(r['complete'] for r in records)
    means = {}
    for category in ('nav', 'recovery'):
        subset = [r for r in plan if r['suite'] == category]
        if subset and all(r['case_id'] in seen and seen[r['case_id']]['complete'] for r in subset):
            # Explicit family mean prevents altered trial counts changing weights.
            means[category] = float(np.mean([np.mean([seen[r['case_id']]['score']
                for r in subset if r['family'] == family]) for family in DIVERSE_FAMILIES]))
        else:
            means[category] = None
    return dict(complete=complete, completed=sum(bool(r['complete']) for r in records),
                expected=len(plan), navigation_score=means['nav'], recovery_score=means['recovery'],
                composite_score=(.7*means['nav']+.3*means['recovery']
                    if complete and suite == 'all' else None))


def perturb(env, kind):
    """Apply deterministic world-frame disturbance at t=2s without a physics tick.

    Keep controller integral, yaw setpoint, prior action and policy GRU memory.
    Refresh Bullet's cached pose/velocity and camera before the next observation.
    """
    if kind not in PERTURBATIONS:
        raise ValueError('Unknown perturbation')
    p, body = env.p, int(env.aviary.DRONE_IDS[0])
    position = env.raw[:3].copy()
    rpy = env.raw[7:10].copy()
    velocity = env.raw[10:13].copy()
    angular = env.raw[13:16].copy()
    if kind == 'low-altitude':
        position[2] = .65
        velocity[2] = -.15
    elif kind == 'lateral-velocity':
        velocity[:2] += [-np.sin(rpy[2])*.5, np.cos(rpy[2])*.5]
    else:
        rpy[2] += .6
    quaternion = p.getQuaternionFromEuler(rpy.tolist())
    p.resetBasePositionAndOrientation(body, position.tolist(), quaternion, physicsClientId=env.client)
    p.resetBaseVelocity(body, linearVelocity=velocity.tolist(), angularVelocity=angular.tolist(), physicsClientId=env.client)
    env.aviary._updateAndStoreKinematicInformation()
    env.raw = np.asarray(env.aviary._getDroneStateVector(0), dtype=np.float64)
    p.performCollisionDetection(physicsClientId=env.client)
    env._camera()
    obs = env._observation()
    if obs['timestamp'] != obs['frame_timestamp']:
        raise RuntimeError('Disturbance camera and telemetry timestamps differ')
    return obs


def rollout(env, case, predict, *, deadline, clock=time.monotonic, trace=False):
    obs = env.reset(seed=case['seed'], family=case['family'])
    rows, info, disturbed = [], {}, False
    for index in range(MAX_STEPS):
        if clock() >= deadline:
            return {**case, 'complete': False, 'status': 'wall-budget', 'score': None,
                    'steps': index, 'disturbance_applied': disturbed, 'trace': rows if trace else None}
        if case['perturbation'] and index == 40:
            obs = perturb(env, case['perturbation'])
            disturbed = True
        action = np.asarray(predict(obs), dtype=np.float32)
        if action.shape != (4,) or not np.isfinite(action).all() or np.max(np.abs(action)) > 1.000001:
            raise ValueError('Policy must return four finite normalized commands')
        obs, _, terminated, truncated, info = env.step(action)
        if trace:
            rows.append({'timestamp': obs['timestamp'], 'position': env.raw[:3].tolist(),
                         'action': action.tolist()})
        if terminated or truncated:
            break
    status, points = score_outcome(info)
    # A recovery flight that fails before disturbance is still a completed zero/
    # exit-score trial; expert feasibility rejects it explicitly below.
    return {**case, 'complete': True, 'status': status, 'score': points,
            'steps': index+1, 'disturbance_applied': disturbed,
            'outcome': {k: v for k, v in info.items() if k != 'motor_rpm'},
            'trace': rows if trace else None}


def validate_preflight(value):
    if value.get('version') != VERSION or value.get('mode') != 'expert' or value.get('source_hashes') != evaluator_identity():
        raise ValueError('Recovery expert preflight identity differs')
    rows = [r for r in value['flights'] if r['suite'] == 'recovery']
    summary = summarize(rows, 'recovery')
    if not summary['complete'] or any(r['status'] != 'success' or not r['disturbance_applied'] for r in rows):
        raise ValueError('Recovery expert preflight is incomplete or infeasible')


def evaluate(output, *, checkpoint=None, suite='all', expert=False, device='mps',
             max_wall_seconds=3600, preflight=None, trace=False, env_factory=None):
    if not np.isfinite(max_wall_seconds) or max_wall_seconds <= 0:
        raise ValueError('Require a finite positive wall budget')
    plan = registered_plan(suite)
    if not expert and suite in ('all', 'recovery'):
        if preflight is None:
            raise ValueError('Recovery requires a successful expert preflight JSON')
        validate_preflight(json.loads(Path(preflight).read_text()))
    if output.exists():
        raise ValueError('Use a fresh output path')
    output.parent.mkdir(parents=True, exist_ok=True)
    from .attitude_sim import AttitudeEnv, AttitudeExpert
    env_factory = env_factory or AttitudeEnv
    identity = evaluator_identity()
    value = dict(version=VERSION, contract=CONTRACT, mode='expert' if expert else 'student',
                 development_only=True, simulator_only=True, suite=suite, registered_plan=plan,
                 source_hashes=identity, flights=[], checkpoint_sha256=None,
                 recovery_preflight_sha256=file_hash(preflight) if preflight else None,
                 disturbance_time_seconds=2., max_simulation_seconds=60.,
                 score_weights={'nav': .7, 'recovery': .3}, device=device if not expert else None)
    start = time.monotonic()
    with env_factory(max_steps=MAX_STEPS) as env:
        value['environment'] = env.settings()
        if not expert:
            import torch
            from .levit_control_model import LevitControlPolicy
            if checkpoint is None:
                raise ValueError('A student checkpoint is required')
            if device == 'mps' and (not torch.backends.mps.is_available() or __import__('os').environ.get('PYTORCH_ENABLE_MPS_FALLBACK') != '0'):
                raise RuntimeError('Strict MPS inference required; no silent fallback')
            saved = torch.load(checkpoint, map_location='cpu', weights_only=False)
            if saved['metadata']['model_contract'] != CONTRACT:
                raise ValueError('Checkpoint model contract differs')
            model = LevitControlPolicy(hover_fraction=env.hover_fraction).to(device)
            model.load_state_dict(saved['model']); model.eval()
            value['checkpoint_sha256'] = file_hash(checkpoint)
            value['checkpoint_epoch'] = saved.get('epoch')
        for case in plan:
            if time.monotonic() >= start+max_wall_seconds:
                break
            if evaluator_identity() != identity:
                raise RuntimeError('Evaluation sources changed')
            if expert:
                # Expert construction needs the scene created by rollout reset.
                teacher = None
                def predict(obs):
                    nonlocal teacher
                    if teacher is None:
                        teacher = AttitudeExpert(env)
                    return teacher.action()[0]
            else:
                hidden = model.initial_state(1)
                def predict(obs):
                    nonlocal hidden
                    with torch.inference_mode():
                        action, hidden = model(torch.from_numpy(obs['frame'][None].copy()).to(device),
                            torch.from_numpy(obs['state'][None]).to(device),
                            torch.from_numpy(obs['previous_action'][None]).to(device), hidden)
                    return action[0].cpu().numpy()
            row = rollout(env, case, predict, deadline=start+max_wall_seconds, trace=trace)
            value['flights'].append(row)
            value.update(summarize(value['flights'], suite))
            value['elapsed_seconds'] = time.monotonic()-start
            atomic_json(output, value)
            print(json.dumps({k: row[k] for k in ('case_id','status','score','complete')}), flush=True)
            if not row['complete']:
                break
    value.update(summarize(value['flights'], suite))
    value['elapsed_seconds'] = time.monotonic()-start
    value['status'] = 'complete' if value['complete'] else 'incomplete-wall-budget'
    atomic_json(output, value)
    return value


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint', type=Path)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--suite', choices=('nav','recovery','all'), default='all')
    p.add_argument('--expert', action='store_true')
    p.add_argument('--device', choices=('mps','cpu'), default='mps', help='CPU is explicit inference only; training remains MPS')
    p.add_argument('--max-wall-seconds', type=float, default=3600)
    p.add_argument('--recovery-preflight', type=Path)
    p.add_argument('--trace', action='store_true')
    args = p.parse_args(argv)
    value = evaluate(args.output, checkpoint=args.checkpoint, suite=args.suite, expert=args.expert,
                     device=args.device, max_wall_seconds=args.max_wall_seconds,
                     preflight=args.recovery_preflight, trace=args.trace)
    return 0 if value['complete'] else 2

if __name__ == '__main__':
    raise SystemExit(main())
