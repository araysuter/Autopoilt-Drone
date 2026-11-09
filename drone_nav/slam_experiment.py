"""Registered GPS-free sensor-surrogate collection and paired policy evaluation."""
import argparse
import json
import shutil
from pathlib import Path
import time
import numpy as np
from .attitude_collection import atomic_json, file_hash
from .scene_suite import DIVERSE_FAMILIES
from .velocity_control import VelocityExpert, perturb_velocity_env, EVALUATION_DISTURBANCE_CONTRACT
from .velocity_collection import SOURCE_FILES as BASE_SOURCES
from .slam_env import SlamEnv
from .slam_model import MODEL_CONTRACT

SOURCE_FILES=tuple(sorted(set(BASE_SOURCES+('slam_experiment.py','slam_env.py','slam_observation.py','slam_model.py','velocity_model.py'))))
REGISTRATION='slam-local-noisy-depth-eight-family-v1'

def source_identity():
    return {name:file_hash(Path(__file__).with_name(name)) for name in SOURCE_FILES}

def plan(split):
    if split not in ('train','validation','development'):raise ValueError('Unregistered split')
    start={'train':1700000,'validation':1710000,'development':1720000}[split]
    return [dict(episode_id=f'{split}-{i:02d}-{disturbance}',seed=start+i,
                 family=family,disturbance=disturbance)
            for i,family in enumerate(DIVERSE_FAMILIES[:8])
            for disturbance in ('baseline','lateral-velocity')]

def collect(output,split,wall_seconds=1800):
    if split not in ('train','validation'):raise ValueError('Never collect development for training')
    if output.exists():raise ValueError('Preserve prior collections')
    output.mkdir(parents=True)
    deadline=time.monotonic()+wall_seconds
    snapshot=output/'source-snapshot';snapshot.mkdir()
    for name in SOURCE_FILES:shutil.copyfile(Path(__file__).with_name(name),snapshot/name)
    result=dict(contract=MODEL_CONTRACT,registration=REGISTRATION,registered_plan=plan(split),
        source_hashes=source_identity(),split=split,status='collecting',eligible_for_training=False,
        sensor_limits='Simulated noisy odometry + ideal rendered depth. No real SLAM or GPS-denied hardware proof.',episodes=[])
    atomic_json(output/'manifest.json',result)
    try:
        for case in plan(split):
            columns={key:[] for key in ('frames','state','maps','actions','timestamps','next_timestamps')}
            error=None;info={};applied=False
            with SlamEnv(max_steps=1200) as env:
                obs=env.reset(seed=case['seed'],family=case['family']);teacher=VelocityExpert(env)
                result['environment']=env.settings()
                for step in range(1200):
                    if time.monotonic()>deadline:raise TimeoutError('Collection wall cap')
                    if case['disturbance']!='baseline' and step==40:
                        obs=perturb_velocity_env(env,case['disturbance'],semantics=EVALUATION_DISTURBANCE_CONTRACT);applied=True
                    try:
                        action,status=teacher.action()
                        if not status['valid']:raise ValueError('Teacher rejected origin')
                    except ValueError as exc:
                        error=str(exc);break
                    following,_,done,truncated,info=env.step(action)
                    for key,value in dict(frames=obs['frame'],state=obs['state'],maps=obs['map'],actions=action,
                        timestamps=obs['timestamp'],next_timestamps=following['timestamp']).items():columns[key].append(value)
                    obs=following
                    if done or truncated:break
            arrays={key:np.asarray(values,dtype=np.uint8 if key=='frames' else np.float64 if 'timestamps' in key else np.float32)
                    for key,values in columns.items()}
            directory=output/case['episode_id'];directory.mkdir()
            np.savez_compressed(directory/'arrays.npz',**arrays)
            eligible=bool(len(arrays['actions']) and info.get('success') and not info.get('collision') and not info.get('out_of_bounds')
                          and not error and (case['disturbance']=='baseline' or applied))
            row={**case,'directory':case['episode_id'],'n':len(arrays['actions']),'eligible_for_training':eligible,
                 'outcome':{k:info.get(k) for k in ('success','collision','out_of_bounds','distance')},'error':error,
                 'disturbance_applied':applied,'files':{'arrays.npz':{'sha256':file_hash(directory/'arrays.npz')}}}
            atomic_json(directory/'episode.json',row);result['episodes'].append(row)
            atomic_json(output/'manifest.json',result)
            print(json.dumps({k:row[k] for k in ('episode_id','n','eligible_for_training')}),flush=True)
        good=all(row['eligible_for_training'] for row in result['episodes'])
        result.update(status='complete' if good else 'failed',eligible_for_training=good)
    except Exception as exc:
        result.update(status='failed',error=str(exc));raise
    finally:atomic_json(output/'manifest.json',result)
    return result


def evaluate(output,checkpoint,map_mode,*,wall_seconds=900,training=False,ablation=False):
    import os,torch
    from .slam_model import SlamVelocityPolicy
    from .velocity_training import strict_mps
    strict_mps();torch.set_num_threads(4)
    if output.exists():raise ValueError('Preserve prior evaluation')
    output.parent.mkdir(parents=True,exist_ok=True)
    saved=torch.load(checkpoint,map_location='cpu',weights_only=False)
    if saved['metadata']['model_contract']!=MODEL_CONTRACT or not saved['trained']:raise ValueError('Trained SLAM contract required')
    trained_mode=saved['identity']['map_mode']
    if trained_mode!=map_mode and not (ablation and trained_mode=='visible' and map_mode=='zero'):
        raise ValueError('Evaluation input differs from training; explicit map ablation required')
    model=SlamVelocityPolicy().to('mps');model.load_state_dict(saved['model']);model.eval()
    split='train' if training else 'development'
    cases=plan(split)
    result=dict(contract=MODEL_CONTRACT,registration=REGISTRATION,split=split,purpose='consumed-development-diagnostic',
        registered_plan=cases,checkpoint_sha256=file_hash(checkpoint),map_mode=map_mode,trained_map_mode=trained_mode,
        ablation=ablation,source_hashes=source_identity(),complete=False,expected=len(cases),flights=[],epoch=saved['epoch'])
    deadline=time.monotonic()+wall_seconds
    for case in cases:
        if time.monotonic()>deadline:break
        with SlamEnv(max_steps=1200) as env:
            obs=env.reset(seed=case['seed'],family=case['family']);hidden=model.initial_state(1)
            trace=[];outcome='timeout';error=None;applied=False
            for step in range(1200):
                if time.monotonic()>deadline:outcome='wall-budget';break
                if case['disturbance']!='baseline' and step==40:
                    try:obs=perturb_velocity_env(env,case['disturbance'],semantics=EVALUATION_DISTURBANCE_CONTRACT);applied=True
                    except ValueError as exc:outcome='invalid';error=str(exc);break
                with torch.inference_mode():
                    maps=obs['map'] if map_mode=='visible' else np.zeros_like(obs['map'])
                    action,hidden=model(torch.from_numpy(obs['frame'][None].copy()).to('mps'),
                        torch.from_numpy(obs['state'][None]).to('mps'),torch.from_numpy(maps[None]).to('mps'),hidden)
                    action=action[0].cpu().numpy()
                if not np.isfinite(action).all():raise ValueError('Nonfinite action')
                obs,_,done,truncated,info=env.step(action)
                trace.append(dict(t=obs['timestamp'],position=env.raw[:3].tolist(),action=action.tolist()))
                if done or truncated:
                    outcome='collision' if info['collision'] else 'exit' if info['out_of_bounds'] else 'success' if info['success'] else 'timeout'
                    if outcome=='success' and case['disturbance']!='baseline' and not applied:outcome='invalid'
                    break
        result['flights'].append({**case,'status':outcome,'error':error,'disturbance_applied':applied,'trace':trace})
        result['outcomes']={k:sum(r['status']==k for r in result['flights']) for k in ('success','collision','exit','timeout','invalid','wall-budget')}
        result['complete']=len(result['flights'])==len(cases) and not result['outcomes']['wall-budget']
        atomic_json(output,result)
        print(json.dumps({**case,'status':outcome}),flush=True)
    atomic_json(output,result)
    return result


def main():
    p=argparse.ArgumentParser();p.add_argument('mode',choices=['collect','evaluate'])
    p.add_argument('--output',type=Path,required=True);p.add_argument('--split',default='train',choices=['train','validation'])
    p.add_argument('--checkpoint',type=Path);p.add_argument('--map-mode',choices=['visible','zero'],default='visible')
    p.add_argument('--wall-seconds',type=int,default=1800);p.add_argument('--training',action='store_true');p.add_argument('--ablation',action='store_true')
    a=p.parse_args()
    if not 10<=a.wall_seconds<=3600:raise ValueError('Bounded collection/evaluation required')
    r=collect(a.output,a.split,a.wall_seconds) if a.mode=='collect' else evaluate(a.output,a.checkpoint,a.map_mode,wall_seconds=a.wall_seconds,training=a.training,ablation=a.ablation)
    return 0 if r.get('status')=='complete' or (r.get('complete') and not r['outcomes']['invalid']) else 2
if __name__=='__main__':raise SystemExit(main())
