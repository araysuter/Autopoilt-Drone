"""Bounded, separately registered velocity-policy learning diagnostics."""
import argparse
import json
import os
from pathlib import Path
import time
import numpy as np
from .velocity_control import (VelocityEnv, VelocityExpert, CONTRACT, DISTURBANCES, perturb_velocity_env,
    LEGACY_DISTURBANCE_CONTRACT, EVALUATION_DISTURBANCE_CONTRACT)
from .scene_suite import DIVERSE_FAMILIES
from .attitude_collection import atomic_json, file_hash
from .velocity_collection import source_identity


LEGACY_EVALUATION_SUITE = 'velocity-diagnostic-route-guard-v1'
EVALUATION_SUITE = 'velocity-diagnostic-physical-disturbance-v2'
CONFIRMATION_SUITE = 'velocity-confirmation-fresh-v1'
CONFIRMATION_SEEDS = tuple(range(1730000, 1730032))
EVALUATION_SUITES = (LEGACY_EVALUATION_SUITE, EVALUATION_SUITE, CONFIRMATION_SUITE)


def evaluation_plan(split='development', recovery=False, suite=EVALUATION_SUITE):
    """Registered diagnostics or explicit fresh confirmation; no data collection."""
    if suite not in EVALUATION_SUITES:
        raise ValueError('Unknown evaluation suite')
    if split not in ('training', 'development'):
        raise ValueError('Unknown diagnostic split')
    if suite == CONFIRMATION_SUITE:
        if split != 'development':
            raise ValueError('Confirmation is separate from training diagnostics')
        families = DIVERSE_FAMILIES[:8]
        if len(families) != 8:
            raise ValueError('Confirmation requires the registered first eight families')
        return [dict(seed=seed, family=families[i % 8],
                     perturbation=DISTURBANCES[i % 3] if recovery else None)
                for i, seed in enumerate(CONFIRMATION_SEEDS)]
    modes = DISTURBANCES if recovery else (None,)
    base = 1700000 if split == 'training' else 1720000
    return [dict(seed=base+i, family=family, perturbation=mode)
            for i, family in enumerate(DIVERSE_FAMILIES[:8]) for mode in modes]


def validate_checkpoint(saved):
    if saved.get('metadata', {}).get('model_contract') != CONTRACT:
        raise ValueError('Wrong policy contract')
    if saved.get('trained') is not True or type(saved.get('epoch')) is not int or saved['epoch'] < 1:
        raise ValueError('Evaluation requires a trained checkpoint at epoch one or later')


def evaluate(output, checkpoint=None, expert=False, split='development', recovery=False, wall_seconds=900,
             suite=EVALUATION_SUITE):
    if output.exists():
        raise ValueError('Preserve prior results; use a fresh output')
    if split not in ('training', 'development') or not 10 <= wall_seconds <= 3600:
        raise ValueError('Invalid bounded diagnostic')
    plan = evaluation_plan(split, recovery, suite)
    disturbance_semantics = (LEGACY_DISTURBANCE_CONTRACT if suite == LEGACY_EVALUATION_SUITE
                             else EVALUATION_DISTURBANCE_CONTRACT)
    output.parent.mkdir(parents=True, exist_ok=True)
    result = dict(contract=CONTRACT, evaluation_suite=suite, disturbance_contract=disturbance_semantics,
                  split='confirmation' if suite == CONFIRMATION_SUITE else split,
                  purpose='confirmation' if suite == CONFIRMATION_SUITE else f'{split}-diagnostic',
                  registered_plan=plan, recovery=recovery, diagnostic_only=True,
                  mode='expert' if expert else 'student', expected=len(plan), complete=False,
                  checkpoint_sha256=file_hash(checkpoint) if checkpoint else None, flights=[],
                  source_sha256={**source_identity(), 'velocity_evaluate.py':file_hash(Path(__file__)),
                                 'velocity_model.py':file_hash(Path(__file__).with_name('velocity_model.py'))},
                  disturbances_expected=sum(case['perturbation'] is not None for case in plan),
                  disturbances_applied=0, recovered_successes=0)
    start=time.monotonic()
    deadline=start+wall_seconds
    if not expert:
        import torch
        from .velocity_model import VelocityPolicy
        if not torch.backends.mps.is_available() or os.environ.get('PYTORCH_ENABLE_MPS_FALLBACK')!='0':
            raise RuntimeError('Strict Studio MPS required')
        saved=torch.load(checkpoint,map_location='cpu',weights_only=False)
        validate_checkpoint(saved)
        model=VelocityPolicy().to('mps');model.load_state_dict(saved['model']);model.eval()
        result['epoch']=saved.get('epoch');del saved
    with VelocityEnv(max_steps=1200) as env:
        result['environment']=env.settings()
        for case in plan:
            if time.monotonic()>deadline:
                break
            obs=env.reset(seed=case['seed'],family=case['family'])
            teacher=VelocityExpert(env) if expert else None
            hidden=None if expert else model.initial_state(1)
            trace=[];info={};status='timeout';error=None;applied=False
            for step in range(1200):
                if time.monotonic()>deadline:
                    status='wall-budget';break
                try:
                    if case['perturbation'] and step==40:
                        obs=perturb_velocity_env(env,case['perturbation'],semantics=disturbance_semantics);applied=True
                    if expert:
                        action,_=teacher.action()
                    else:
                        with torch.inference_mode():
                            prediction,hidden=model(torch.from_numpy(obs['frame'][None].copy()).to('mps'),torch.from_numpy(obs['state'][None]).to('mps'),hidden)
                            action=prediction[0].cpu().numpy()
                    if action.shape != (3,) or not np.isfinite(action).all():
                        raise ValueError('Invalid policy output')
                    obs,_,done,truncated,info=env.step(action)
                    trace.append(dict(t=obs['timestamp'],position=env.raw[:3].tolist(),action=action.tolist()))
                    if done or truncated:
                        status='collision' if info['collision'] else 'exit' if info['out_of_bounds'] else 'success' if info['success'] else 'timeout'
                        if status == 'success' and case['perturbation'] and not applied:
                            status='invalid-expert-or-disturbance'
                            error='Goal reached before the required disturbance was applied'
                        break
                except ValueError as exc:
                    status='invalid-expert-or-disturbance';error=str(exc);break
            row=dict(**case,status=status,error=error,disturbance_applied=applied,steps=len(trace),trace=trace,
                     outcome={k:v for k,v in info.items() if k not in ('motor_rpm','attitude_commands')})
            result['flights'].append(row)
            result['outcomes']={s:sum(r['status']==s for r in result['flights']) for s in ('success','collision','exit','timeout','invalid-expert-or-disturbance','wall-budget')}
            result['disturbances_applied']=sum(bool(r['disturbance_applied']) for r in result['flights'])
            result['recovered_successes']=sum(r['status']=='success' and r['perturbation'] is not None
                                              and r['disturbance_applied'] for r in result['flights'])
            result['elapsed_seconds']=time.monotonic()-start
            # Completion means every planned trial was attempted, not qualification.
            result['complete']=len(result['flights'])==len(plan) and not result['outcomes']['wall-budget']
            atomic_json(output,result)
            print(json.dumps({k:row[k] for k in ('seed','family','perturbation','status')}),flush=True)
    atomic_json(output,result)
    return result


def main():
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True)
    group=p.add_mutually_exclusive_group(required=True);group.add_argument('--checkpoint',type=Path);group.add_argument('--expert',action='store_true')
    p.add_argument('--split',choices=['training','development'],default='development');p.add_argument('--recovery',action='store_true')
    p.add_argument('--suite',choices=EVALUATION_SUITES,default=EVALUATION_SUITE)
    p.add_argument('--wall-seconds',type=int,default=900);a=p.parse_args()
    r=evaluate(a.output,a.checkpoint,a.expert,a.split,a.recovery,a.wall_seconds,a.suite)
    return 0 if r['complete'] and not r.get('outcomes',{}).get('invalid-expert-or-disturbance') else 2


if __name__=='__main__':
    raise SystemExit(main())
