"""Bounded train-only velocity learner visits with causal expert labels.

MPS evaluates the learner; CPU runs simulator physics. Teacher labels each
visited source state before actor/teacher execution. Invalid origins and failed
recoveries remain in raw data and are ineligible. This extension never edits or
relabels the original expert curriculum.
"""
from __future__ import annotations
import argparse
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import shutil
import time
import numpy as np
from .attitude_collection import atomic_json, file_hash
from .velocity_collection import CONTRACT, SOURCE_FILES, _episode, flight_plan

SCHEMA = 'velocity-dagger-v1'


class MPSActor:
    def __init__(self, checkpoint):
        import torch
        from .velocity_model import VelocityPolicy
        if not torch.backends.mps.is_available() or os.environ.get('PYTORCH_ENABLE_MPS_FALLBACK') != '0':
            raise RuntimeError('Learner visits require strict MPS with fallback disabled')
        saved = torch.load(checkpoint, map_location='cpu', weights_only=False)
        if saved.get('metadata',{}).get('model_contract') != CONTRACT:
            raise ValueError('Learner checkpoint contract differs')
        self.torch = torch
        self.model = VelocityPolicy().to('mps').eval().requires_grad_(False)
        self.model.load_state_dict(saved['model'], strict=True)
        self.hidden = self.model.initial_state(1)

    def action(self, obs):
        t = self.torch
        with t.inference_mode():
            action,self.hidden = self.model(
                t.from_numpy(obs['frame'].copy()[None]).to('mps'),
                t.from_numpy(obs['state'].copy()[None]).to('mps'),self.hidden)
        value = action[0].cpu().numpy()
        if value.shape != (3,) or not np.isfinite(value).all():
            raise ValueError('Learner command violates velocity contract')
        return np.clip(value,-1,1)


class RollinEnv:
    def __init__(self, env, actor):
        self.env, self.actor = env, actor
        self.behavior_actor = []
        self.actor_commands = []
    def __getattr__(self,key): return getattr(self.env,key)
    def step(self, expert_action):
        obs = self.env._observation()
        # Advance the recurrent actor through the entire real observation history.
        proposed = self.actor.action({'frame':obs['frame'],'state':obs['state']})
        use_actor = 2.-1e-8 <= float(obs['timestamp']) < 3.-1e-8
        self.behavior_actor.append(use_actor)
        self.actor_commands.append(proposed)
        return self.env.step(proposed if use_actor else expert_action)


def collect(output, checkpoint, *, wall_seconds=900., actor_factory=MPSActor,
            env_factory=None, expert_factory=None):
    if not math.isfinite(wall_seconds) or not 0 < wall_seconds <= 1800:
        raise ValueError('Wall bound must be positive and <=1800')
    output, checkpoint = Path(output).resolve(),Path(checkpoint).resolve()
    if output.is_relative_to(Path('/Volumes')):
        raise ValueError('Collect locally; mirror only after mounted NAS verification')
    checkpoint_sha = file_hash(checkpoint)
    if env_factory is None or expert_factory is None:
        from .velocity_control import VelocityEnv,VelocityExpert
        env_factory = env_factory or VelocityEnv
        expert_factory = expert_factory or VelocityExpert
    plan = [row for row in flight_plan('train') if row['disturbance']=='baseline']
    output.mkdir(parents=True,exist_ok=False)
    snapshot=output/'source-snapshot'; snapshot.mkdir()
    sources={}
    for name in (*SOURCE_FILES,'velocity_dagger.py','velocity_model.py'):
        shutil.copyfile(Path(__file__).parent/name,snapshot/name)
        sources[name]=file_hash(snapshot/name)
    value={'schema':SCHEMA,'contract':CONTRACT,'split':'train','status':'collecting',
           'simulator_only':True,'eligible_for_training':False,'checkpoint_sha256':checkpoint_sha,
           'source_hashes':sources,'created_at_utc':datetime.now(timezone.utc).isoformat(),
           'collection':{'flight_plan':plan,'wall_seconds':wall_seconds,'device':'mps_actor_cpu_simulator',
                'actor_window_seconds':[2.,3.],'label_timing':'expert_preaction_actual_visited_state',
                'student_inputs':['frame','state'],'dagger':True,'teacher_safety_takeover':'after_3_seconds'},
           'episodes':[]}
    atomic_json(output/'manifest.json',value)
    deadline=time.monotonic()+wall_seconds
    try:
        for item in plan:
            if time.monotonic()>=deadline: break
            if file_hash(checkpoint)!=checkpoint_sha: raise ValueError('Checkpoint changed during collection')
            actor=actor_factory(checkpoint)
            env=env_factory(max_steps=1200)
            try:
                env.reset(seed=item['seed'],family=item['family'])
                wrapper=RollinEnv(env,actor)
                arrays,labels,events,outcome=_episode(wrapper,expert_factory(env),
                    disturbance='baseline',deadline=deadline,max_steps=1200)
                arrays['behavior_actor']=np.asarray(wrapper.behavior_actor,dtype=np.bool_)
                arrays['learner_actions']=np.asarray(wrapper.actor_commands,dtype=np.float32).reshape(-1,3)
                visited=bool(arrays['behavior_actor'].any())
                outcome['learner_visited']=visited
                outcome['eligible_for_training']=bool(outcome['eligible_for_training'] and visited)
                if not outcome['eligible_for_training']: arrays['eligible_for_training'][:]=False
                for index,row in enumerate(labels):
                    if row['transition_executed']:
                        row['behavior_policy']='velocity_learner' if wrapper.behavior_actor[index] else 'velocity_geometry_expert'
            finally: env.close()
            directory=output/item['episode_id'];directory.mkdir()
            np.savez_compressed(directory/'arrays.npz',**arrays)
            atomic_json(directory/'labels.json',labels)
            atomic_json(directory/'disturbances.json',events)
            record={**item,'directory':item['episode_id'],'layout_id':f"{item['seed']}:{item['family']}",
                    'n':len(arrays['state']),'outcome':outcome,'eligible_for_training':outcome['eligible_for_training'],
                    'files':{name:{'sha256':file_hash(directory/name)}
                             for name in ('arrays.npz','labels.json','disturbances.json')}}
            atomic_json(directory/'episode.json',record)
            value['episodes'].append(record)
            atomic_json(output/'manifest.json',value)
        complete=len(value['episodes'])==len(plan)
        eligible=complete and all(row['eligible_for_training'] for row in value['episodes'])
        value.update(status='complete' if eligible else 'failed' if complete else 'incomplete',
                     eligible_for_training=bool(eligible))
    except Exception as failure:
        value.update(status='failed',error=f'{type(failure).__name__}: {failure}')
        atomic_json(output/'manifest.json',value)
        raise
    atomic_json(output/'manifest.json',value)
    return value



def validate_manifest(path, *, require_complete=True):
    path=Path(path)
    if path.is_dir(): path/='manifest.json'
    value=json.loads(path.read_text())
    plan=[row for row in flight_plan('train') if row['disturbance']=='baseline']
    if (value.get('schema')!=SCHEMA or value.get('contract')!=CONTRACT or value.get('split')!='train'
            or value['collection']['flight_plan']!=plan):
        raise ValueError('Learner correction contract or train-only plan differs')
    if require_complete and (value.get('status')!='complete' or not value.get('eligible_for_training')
                             or len(value['episodes'])!=8):
        raise ValueError('Learner correction collection is incomplete or failed')
    for name,sha in value['source_hashes'].items():
        if Path(name).name!=name or file_hash(path.parent/'source-snapshot'/name)!=sha:
            raise ValueError('Learner collection source identity differs')
    for index,record in enumerate(value['episodes']):
        if index>=8 or any(record[key]!=child for key,child in plan[index].items()):
            raise ValueError('Learner collection layout identity differs')
        directory=path.parent/record['episode_id']
        for name in ('arrays.npz','labels.json','disturbances.json'):
            if file_hash(directory/name)!=record['files'][name]['sha256']:
                raise ValueError('Learner correction file hash differs')
        with np.load(directory/'arrays.npz',allow_pickle=False) as data:
            n=record['n']
            for name,tail in {'frames':(224,224,3),'state':(13,),'actions':(3,),
                    'actual_applied_actions':(3,),'learner_actions':(3,),'behavior_actor':(),
                    'timestamps':(),'eligible_for_training':(),'terminal':()}.items():
                if data[name].shape!=(n,*tail) or not np.isfinite(data[name]).all():
                    raise ValueError(f'Invalid learner correction array {name}')
            if n and (data['frames'].dtype!=np.uint8 or np.any(data['terminal'][:-1])
                      or not np.all(np.diff(data['timestamps'])>0)):
                raise ValueError('Learner correction episode ordering differs')
            expected=(data['timestamps']>=2.-1e-8)&(data['timestamps']<3.-1e-8)
            if not np.array_equal(data['behavior_actor'],expected):
                raise ValueError('Learner command window differs')
            if require_complete and (not n or not expected.any() or not record['eligible_for_training']
                                     or not data['eligible_for_training'].all()):
                raise ValueError('Learner correction episode is ineligible')
    return value


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',required=True)
    parser.add_argument('--learner-checkpoint',required=True)
    parser.add_argument('--wall-seconds',type=float,default=900.)
    args=parser.parse_args()
    result=collect(args.output,args.learner_checkpoint,wall_seconds=args.wall_seconds)
    print(json.dumps({'status':result['status'],'episodes':len(result['episodes'])}))
    return 0 if result['status']=='complete' else 1

if __name__=='__main__': raise SystemExit(main())
