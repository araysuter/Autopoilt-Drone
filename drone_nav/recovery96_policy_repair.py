"""Bounded current-policy failure/recovery pilot; fresh train layouts only.

New data schema: full student prefixes exceed the old v3 forty-step cap.
No existing trainer is allowed to silently consume this schema.
"""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path
import time
import numpy as np
from .attitude_collection import atomic_json, file_hash
from .recovery96_collection import MODEL_CONTRACT, SHAPES, DTYPES, _write_episode, validate_episode_arrays
from .recovery96_env import RecoveryEnv
from .recovery96_wallrepair import WallRecoveryExpert
from .slam96_collection import _inputs
from .velocity_collection import _json_value
from .scene_suite import DIVERSE_FAMILIES

SCHEMA='recovery96-actual-policy-fullhistory-repair-v1'
PARENT_SHA='b4c3840e7500985bb25192a425f9359c1c0d62ed967b674817cb81c15a3ff0ac'
MAX_STEPS=1800


def observation_hash(inputs):
    h=hashlib.sha256()
    for key in ('frames','state','maps'):
        a=np.ascontiguousarray(inputs[key]);h.update(key.encode());h.update(a.tobytes())
    return h.hexdigest()


def takeover_step(trace,status,lead=40):
    if status not in ('collision','exit','timeout'):raise ValueError('Only failed scout flights')
    danger=next((i for i,x in enumerate(trace) if x.get('clearance',999)<.80 and x['distance']>1.5),None)
    if danger is not None:return max(1,min(danger,len(trace)-lead))
    if status=='timeout':
        # First near-goal two-second stall, rather than waiting until timeout.
        for end in range(40,len(trace)):
            tail=trace[end-40:end]
            if all(.22<x['distance']<1.5 and x['speed']<.06 for x in tail):
                return max(1,end-40)
        return max(1,len(trace)-200)
    return max(1,len(trace)-lead)


def validate(raw,takeover):
    # Reuse shape/time/causality checks, explicitly replacing only v3 prefix cap.
    check={**raw,'behavior_student':np.zeros(len(raw['actions']),dtype=np.bool_)}
    n=validate_episode_arrays(check)
    expected=np.arange(n)<takeover
    if not np.array_equal(raw['behavior_student'],expected):raise ValueError('Prefix attribution mismatch')
    if not np.allclose(raw['actions'][~expected],raw['executed_actions'][~expected],rtol=0,atol=1e-6):
        raise ValueError('Teacher did not execute recorded corrective labels')
    return n


class Actor:
    def __init__(self,path):
        import torch
        from .velocity_training import strict_mps
        from .recovery96_model import RecoveryPolicy
        strict_mps();torch.set_num_threads(2);torch.mps.set_per_process_memory_fraction(.3)
        if file_hash(path)!=PARENT_SHA:raise ValueError('Wrong selected checkpoint')
        saved=torch.load(path,map_location='cpu',weights_only=False)
        if saved.get('metadata',{}).get('model_contract')!=MODEL_CONTRACT:raise ValueError('Wrong model contract')
        self.model=RecoveryPolicy().to('mps');self.model.load_state_dict(saved['model'],strict=True);self.model.eval()
        if any(not torch.isfinite(p).all().item() for p in self.model.parameters()):raise ValueError('Nonfinite weights')
    def reset(self):self.hidden=self.model.initial_state(1)
    def __call__(self,inputs):
        import torch
        with torch.inference_mode():
            a,self.hidden=self.model(torch.from_numpy(inputs['frames'][None]).to('mps'),
                torch.from_numpy(inputs['state'][None]).to('mps'),
                torch.from_numpy(inputs['maps'][None].astype(np.float32)).to('mps'),self.hidden)
            action=a[0].cpu().numpy()
        if action.shape!=(3,) or not np.isfinite(action).all() or np.any(abs(action)>1.000001):raise ValueError('Invalid student action')
        return action


def scout(case,actor,deadline):
    env=RecoveryEnv(noise_profile='low-drift',max_steps=MAX_STEPS)
    try:
        obs=env.reset(seed=case['seed'],family=case['family'],scenario='baseline');actor.reset();trace=[];status='timeout'
        for step in range(1200):
            if time.monotonic()>deadline:raise TimeoutError('Collection budget reached')
            inputs=_inputs(obs);action=actor(inputs);clearance=float(env.teacher_clearance())
            obs,_,done,truncated,info=env.step(action)
            trace.append(dict(step=step,clearance=clearance,input_sha256=observation_hash(inputs),action=action.tolist(),
                distance=float(info['distance']),speed=float(info['horizontal_speed']),position=env.raw[:3].tolist()))
            if done or truncated:
                status='collision' if info.get('collision') else 'exit' if info.get('out_of_bounds') or info.get('altitude_violation') else 'success' if info.get('success') else 'timeout'
                break
        return dict(case=case,status=status,trace=trace,simulator_only=True,checkpoint_sha256=PARENT_SHA)
    finally:env.close()


def repair(case,trace,takeover,deadline):
    env=RecoveryEnv(noise_profile='low-drift',max_steps=MAX_STEPS)
    columns={k:[] for k in SHAPES};labels=[];info={};done=truncated=False
    try:
        obs=env.reset(seed=case['seed'],family=case['family'],scenario='baseline');expert=WallRecoveryExpert(env)
        for step in range(MAX_STEPS):
            if time.monotonic()>deadline:raise TimeoutError('Collection budget reached')
            inputs=_inputs(obs);stamp=float(obs['timestamp']);student=step<takeover
            if student and observation_hash(inputs)!=trace[step]['input_sha256']:
                raise ValueError(f'Replay observation differs before takeover at {step}')
            target,details=expert.action();target=np.asarray(target,np.float32)
            if details.get('valid') is not True or target.shape!=(3,) or not np.isfinite(target).all() or np.any(abs(target)>1.000001):
                raise ValueError('Invalid teacher label')
            action=np.asarray(trace[step]['action'],np.float32) if student else target
            following,_,done,truncated,info=env.step(action)
            distance=float(np.linalg.norm(inputs['state'][:2]))
            values={**inputs,'actions':target.copy(),'executed_actions':np.asarray(info['applied_action'],np.float32),
                'behavior_student':student,'timestamps':stamp,'next_timestamps':float(following['timestamp']),
                'terminal':bool(done or truncated),'teacher_valid':True,'critical':step>=max(0,takeover-40),
                'recovery':not student,'goal_capture':distance<1.5}
            for k,v in values.items():columns[k].append(v)
            labels.append(dict(step=step,timestamp=stamp,valid=True,status=_json_value(details),
                behavior_policy='recorded_selected_parent' if student else 'wall_recovery_expert',
                label_policy='wall_recovery_expert',privileged_diagnostics_only=True,transition_executed=True))
            obs=following
            if done or truncated:break
        raw={k:np.asarray(v,dtype=DTYPES[k]).reshape((-1,*SHAPES[k])) for k,v in columns.items()}
        validate(raw,min(takeover,len(raw['actions'])))
        eligible=bool(info.get('success') and done and not truncated and len(raw['actions'])>takeover+20
            and not any(info.get(k) for k in ('collision','out_of_bounds','altitude_violation'))
            and info.get('distance',999)<.22 and info.get('horizontal_speed',999)<.08 and info.get('goal_hold_steps',0)>=20)
        outcome={**_json_value(info),'eligible_for_training':eligible,'full_history_from_launch':True,
            'prefix_observations_verified':True,'takeover_step':takeover,'terminated':bool(done),'truncated':bool(truncated)}
        events=[dict(kind='expert_takeover',step=takeover,timestamp=takeover*.05,source='actual_failed_autonomous_scout')]
        return raw,labels,events,outcome
    finally:env.close()


def main():
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);p.add_argument('--parent',type=Path,required=True)
    p.add_argument('--cases',type=int,default=4);p.add_argument('--wall-seconds',type=float,default=1800)
    a=p.parse_args()
    if not 1<=a.cases<=20 or not 0<a.wall_seconds<=7200:raise ValueError('Bounded pilot required')
    a.output.mkdir(parents=True,exist_ok=False)
    families=['alternating_gates','wide_slalom','central_islands','crate_maze']+[f for f in DIVERSE_FAMILIES if f not in ('alternating_gates','wide_slalom','central_islands','crate_maze')]
    cases=[dict(episode_id=f'train-{i:02}-policy-repair',seed=1940000+i,family=f,layout_id=f'194{i:04}:{f}',scenario='actual-policy-failure-repair') for i,f in enumerate(families[:a.cases])]
    manifest=dict(schema=SCHEMA,model_contract=MODEL_CONTRACT,split='train',registered_plan=cases,checkpoint_sha256=PARENT_SHA,
        status='collecting',episodes=[],scouts=[],eligible_for_training=False,trainer_integration='pending_review',
        collection_source_sha256=file_hash(Path(__file__)),simulator_only=True,device='mps',max_steps=MAX_STEPS)
    atomic_json(a.output/'manifest.json',manifest);deadline=time.monotonic()+a.wall_seconds
    try:
        actor=Actor(a.parent)
        for case in cases:
            evidence=scout(case,actor,deadline);filename=case['episode_id']+'-scout.json';atomic_json(a.output/filename,evidence)
            manifest['scouts'].append(dict(case=case,status=evidence['status'],path=filename,sha256=file_hash(a.output/filename)))
            if evidence['status']!='success':
                take=takeover_step(evidence['trace'],evidence['status'])
                arrays,labels,events,outcome=repair(case,evidence['trace'],take,deadline)
                row=_write_episode(a.output,case,arrays,labels,events,outcome);manifest['episodes'].append(row)
                print(json.dumps(dict(family=case['family'],scout=evidence['status'],takeover_step=take,frames=row['n'],qualified=row['eligible_for_training'])),flush=True)
            atomic_json(a.output/'manifest.json',manifest)
        manifest['status']='collected_pending_review'
    except Exception as e:
        manifest.update(status='needs_review',error=f'{type(e).__name__}: {e}');raise
    finally:
        manifest.update(total_frames=sum(x['n'] for x in manifest['episodes']),qualified_flights=sum(x['eligible_for_training'] for x in manifest['episodes']))
        atomic_json(a.output/'manifest.json',manifest)
        atomic_json(a.output/'manifest.sha256.json',dict(sha256=file_hash(a.output/'manifest.json')))

if __name__=='__main__':main()
