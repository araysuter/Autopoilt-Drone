"""Compare v3 simulator policies on identical development launches and time limits.

One invocation evaluates one immutable checkpoint and launch condition. Results
retain separate completion, contact, exit and timeout counts for every scenario.
"""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from functools import partial
import json
import multiprocessing
import os
from pathlib import Path
import platform
from hashlib import sha256

import numpy as np
import torch
from drone_nav.attitude_collection import atomic_json, file_hash
from drone_nav import visual_slam
from drone_nav.catalog_collection import CatalogVelocityEnv
from drone_nav.dense_stella import DENSE_CONFIG, make_profile_slam
from drone_nav.real_slam_evaluation import Full60Env, fly
from drone_nav.real_slam_model import RealSlamPolicy
from drone_nav.recovery96_evaluation import evaluation_plan
from drone_nav.recovery96_env import RecoveryEnv


SCENARIOS = ('baseline', 'cross-track-late-correction', 'near-goal-overshoot')


class CatalogProbeEnv(CatalogVelocityEnv):
    step = RecoveryEnv.step
    _goal_capture = RecoveryEnv._goal_capture

    def reset_case(self, route):
        obs = self.reset_route(route)
        self._goal_hold_steps = 0
        return obs


def initialize(args):
    global model, mapper, config, residual_scale
    config = args
    torch.set_num_threads(1)
    model = RealSlamPolicy(map_size=96, gps_goal=True, goal_velocity=True, goal_history=True, dense_maps=True)
    saved = torch.load(args.checkpoint, map_location='cpu', weights_only=False)
    residual_scale = None
    if saved.get('contract') == 'live-stella-planar-lidar-residual-ppo-v1':
        from range_control import CONTRACT, RESIDUAL_CONTRACT
        if saved.get('sensor_contract') != CONTRACT or saved.get('residual_contract') != RESIDUAL_CONTRACT:
            raise ValueError('Missing or mismatched planar range input contract')
        residual_scale = float(saved['residual_scale'])
        if not 0 < residual_scale <= 1:
            raise ValueError('Invalid range residual scale')
    model.load_state_dict(saved['model'], strict=True)
    model = model.to(args.device).eval()
    mapper = partial(make_profile_slam, bridge=args.bridge.resolve(), vocabulary=args.vocabulary.resolve(), mapper_config=DENSE_CONFIG)


def run_case(case):
    env_type = CatalogProbeEnv if config.diagnostic_routes else Full60Env
    if config.launch == 'setback':
        from launch_setback import SetbackFull60Env
        env_type = SetbackFull60Env
    horizon = config.full_limit if config.diagnostic_routes or case['scenario'] == 'baseline' else config.recovery_limit
    with env_type(slam_size=448, max_steps=horizon) as env:
        hidden = model.initial_state(1)
        start = None
        prior = None
        @torch.inference_mode()
        def act(frame, state, raster):
            nonlocal hidden, start, prior
            if start is None:
                start = env.raw[:3].copy()
                if residual_scale is not None or config.prior_only:
                    from range_control import RangeActionPrior
                    prior = RangeActionPrior('lidar')
            if config.prior_only:
                return prior.command(env)
            inputs = [torch.from_numpy(np.array(x[None])).to(config.device) for x in (frame, state, raster)]
            action, hidden = model(*inputs, hidden)
            action = action[0].cpu().numpy()
            if residual_scale is not None:
                from range_control import blend_residual
                return blend_residual(prior.command(env), action, residual_scale)
            return action
        flight = fly(case, act, env=env, slam_factory=mapper, guard=lambda: None, map_size=96,
                     gps_goal=True, goal_velocity=True, goal_history=True)
        positions = np.array([step['post_action_privileged_diagnostic']['world_position'] for step in flight['trace']])
        distances = np.linalg.norm(positions-env.goal, axis=1)
        endtime = flight['trace'][-1]['post_action_privileged_diagnostic']['timestamp']
        case_id = {key:case[key] for key in ('episode_id','family','seed','scenario')}
        summary = dict(**case_id, status=flight['status'], seconds=endtime, steps=len(positions),
                       before_contact_or_end_goal_closure_m=float(np.linalg.norm(start-env.goal)-distances.min()),
                       start=start.tolist(), end=positions[-1].tolist(), goal=env.goal.tolist(),
                       tracked_frames=sum(t['tracking_status']=='tracked' for t in flight['trace']))
        if config.launch == 'setback' and env.launch_adjustment is not None:
            summary['setback'] = env.launch_adjustment
    atomic_json(config.output/(case['episode_id']+'.json'), dict(summary=summary, trace=flight['trace']))
    return summary


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--launch',choices=['historical','setback'],required=True)
    p.add_argument('--device',choices=['cpu','mps','cuda'],default='cpu')
    p.add_argument('--prior-only',action='store_true',
                   help='Compare the additional planar range sensor controller alone, with zero learned correction')
    p.add_argument('--bridge',type=Path,required=True)
    p.add_argument('--vocabulary',type=Path,required=True)
    p.add_argument('--families',nargs='+')
    p.add_argument('--diagnostic-routes',type=Path,
                   help='Evaluate exact train-only launch records. These results are training probes.')
    p.add_argument('--scenarios',nargs='+',choices=SCENARIOS,default=list(SCENARIOS))
    p.add_argument('--workers',type=int,default=2)
    p.add_argument('--full-limit',type=int,default=3600)
    p.add_argument('--recovery-limit',type=int,default=1200)
    a=p.parse_args()
    if min(a.workers,a.full_limit,a.recovery_limit)<1:
        p.error('workers and step limits must be positive')
    if a.diagnostic_routes:
        if a.launch!='historical':
            p.error('A diagnostic catalog already specifies its exact launch poses')
        routes=json.loads(a.diagnostic_routes.read_text())['routes']
        if not routes or any(r['split']!='train' or not r['trainingEligible'] for r in routes):
            p.error('Diagnostic catalogs must contain only training-eligible training routes')
        plan=[dict(r,episode_id=r['id']) for r in routes]
    else:
        plan=evaluation_plan('full')
    if a.families and set(a.families)-{c['family'] for c in plan}:
        p.error('Unknown development family')
    plan=[c for c in plan if (a.diagnostic_routes or c['scenario'] in a.scenarios) and (not a.families or c['family'] in a.families)]
    ids=[c['episode_id'] for c in plan]
    if not ids or len(set(ids))!=len(ids) or any(Path(i).name!=i or not i for i in ids):
        p.error('Expected distinct file-safe episode IDs')
    a.output.mkdir(parents=True, exist_ok=False)
    receipt=dict(split='training-probe' if a.diagnostic_routes else 'development',
                 catalog_sha256=file_hash(a.diagnostic_routes) if a.diagnostic_routes else None,
                 checkpoint_sha256=file_hash(a.checkpoint), prior_only=a.prior_only, launch=a.launch, device=a.device,
                 full_limit=a.full_limit,recovery_limit=a.recovery_limit,bridge_sha256=file_hash(a.bridge),
                 bridge_client_sha256=file_hash(visual_slam.__file__),
                 bridge_runtime_image=os.environ.get('STELLA_RUNTIME_IMAGE'), host_id=sha256(platform.node().encode()).hexdigest(),
                 vocabulary_sha256=file_hash(a.vocabulary), plan=ids, evaluation_sha256=file_hash(Path(__file__)))
    atomic_json(a.output/'plan.json',receipt)
    with ProcessPoolExecutor(max_workers=a.workers, mp_context=multiprocessing.get_context('spawn'),
                             initializer=initialize, initargs=(a,)) as pool:
        rows=list(pool.map(run_case,plan))
    groups={}
    for scenario in sorted({r['scenario'] for r in rows}):
        cases=[r for r in rows if r['scenario']==scenario]
        groups[scenario]=dict(outcomes=dict(Counter(r['status'] for r in cases)), flights=len(cases),
            median_goal_closure_m=float(np.median([r['before_contact_or_end_goal_closure_m'] for r in cases])))
    atomic_json(a.output/'summary.json',dict(**receipt,groups=groups,flights=rows))
    print(json.dumps(groups),flush=True)


if __name__=='__main__':
    main()
