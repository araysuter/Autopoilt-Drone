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
WINDOW_SCHEMA = 'velocity-dagger-variable-rollin-v2'
WINDOW_PROFILE = 'registered-windows-v2'
WINDOWS = ((2.,4.), (8.,10.), (16.,18.), (24.,26.))


def source_identity():
    return {name:file_hash(Path(__file__).parent/name)
            for name in (*SOURCE_FILES,'velocity_dagger.py','velocity_model.py')}


def registered_plan(profile='early-v1'):
    base=[row for row in flight_plan('train') if row['disturbance']=='baseline']
    if profile == 'early-v1': return base
    if profile != WINDOW_PROFILE: raise ValueError('Unknown registered learner roll-in profile')
    return [{**row,'episode_id':row['episode_id']+f'-rollin-{int(a):02d}-{int(b):02d}',
             'actor_window_seconds':[a,b]} for row in base for a,b in WINDOWS]


def rejection_summary(records):
    reasons={}
    for record in records:
        if record['eligible_for_training']: continue
        out=record['outcome']
        reason=out.get('error') or next((k for k in ('collision','out_of_bounds','wall_budget_reached') if out.get(k)), 'incomplete_or_unqualified')
        reasons[reason]=reasons.get(reason,0)+1
    return dict(attempted=len(records),eligible=sum(r['eligible_for_training'] for r in records),
                rejected=sum(reasons.values()),rejection_reasons=reasons)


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
    def __init__(self, env, actor, window=(2.,3.)):
        if len(window)!=2 or not all(math.isfinite(v) for v in window) or not 0 <= window[0] < window[1] <= 60:
            raise ValueError("Invalid causal learner window")
        self.env, self.actor = env, actor
        self.window = tuple(window)
        self.behavior_actor = []
        self.actor_commands = []
    def __getattr__(self,key): return getattr(self.env,key)
    def step(self, expert_action):
        obs = self.env._observation()
        # Advance the recurrent actor through the entire real observation history.
        proposed = self.actor.action({'frame':obs['frame'],'state':obs['state']})
        use_actor = self.window[0]-1e-8 <= float(obs['timestamp']) < self.window[1]-1e-8
        self.behavior_actor.append(use_actor)
        self.actor_commands.append(proposed)
        return self.env.step(proposed if use_actor else expert_action)


def collect(output, checkpoint, *, wall_seconds=900., actor_factory=MPSActor,
            env_factory=None, expert_factory=None, profile='early-v1'):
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
    plan = registered_plan(profile)
    output.mkdir(parents=True,exist_ok=False)
    snapshot=output/'source-snapshot'; snapshot.mkdir()
    sources={}
    for name in (*SOURCE_FILES,'velocity_dagger.py','velocity_model.py'):
        shutil.copyfile(Path(__file__).parent/name,snapshot/name)
        sources[name]=file_hash(snapshot/name)
    value={'schema':WINDOW_SCHEMA if profile==WINDOW_PROFILE else SCHEMA,'contract':CONTRACT,'split':'train','status':'collecting',
           'simulator_only':True,'eligible_for_training':False,'checkpoint_sha256':checkpoint_sha,
           'source_hashes':sources,'created_at_utc':datetime.now(timezone.utc).isoformat(),
           'collection':{'flight_plan':plan,'wall_seconds':wall_seconds,'device':'mps_actor_cpu_simulator',
                'profile':profile,'actor_window_seconds':[2.,3.] if profile=='early-v1' else [list(w) for w in WINDOWS],'label_timing':'expert_preaction_actual_visited_state',
                'student_inputs':['frame','state'],'dagger':True,'teacher_safety_takeover':'after_registered_actor_window'},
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
                window=item.get('actor_window_seconds',[2.,3.])
                wrapper=RollinEnv(env,actor,window)
                arrays,labels,events,outcome=_episode(wrapper,expert_factory(env),
                    disturbance='baseline',deadline=deadline,max_steps=1200)
                arrays['behavior_actor']=np.asarray(wrapper.behavior_actor,dtype=np.bool_)
                arrays['learner_actions']=np.asarray(wrapper.actor_commands,dtype=np.float32).reshape(-1,3)
                visited=bool(arrays['behavior_actor'].any())
                outcome['learner_visited']=visited
                completed=bool(len(arrays['timestamps']) and arrays['next_timestamps'][-1]>=window[1]-1e-8)
                takeover=bool(np.any(arrays['timestamps']>=window[1]-1e-8))
                outcome['actor_window_completed']=completed
                outcome['teacher_takeover_executed']=takeover
                outcome['eligible_for_training']=bool(outcome['eligible_for_training'] and visited and completed and takeover)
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
            value['eligibility_summary']=rejection_summary(value['episodes'])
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



def validate_manifest(path, *, require_complete=True, expected_source_hashes=None):
    path=Path(path)
    if path.is_dir(): path/='manifest.json'
    value=json.loads(path.read_text())
    profile=value['collection'].get('profile','early-v1')
    plan=registered_plan(profile)
    schema=WINDOW_SCHEMA if profile==WINDOW_PROFILE else SCHEMA
    if (value.get('schema')!=schema or value.get('contract')!=CONTRACT or value.get('split')!='train'
            or value['collection']['flight_plan']!=plan):
        raise ValueError('Learner correction contract or train-only plan differs')
    if require_complete and (value.get('status')!='complete' or not value.get('eligible_for_training')
                             or len(value['episodes'])!=len(plan)):
        raise ValueError('Learner correction collection is incomplete or failed')
    if set(value['source_hashes'])!=set(source_identity()):
        raise ValueError('Learner collection source file set differs')
    if expected_source_hashes is not None and value['source_hashes']!=expected_source_hashes:
        raise ValueError('Learner collection source differs from pinned source')
    for name,sha in value['source_hashes'].items():
        if Path(name).name!=name or file_hash(path.parent/'source-snapshot'/name)!=sha:
            raise ValueError('Learner collection source identity differs')
    for index,record in enumerate(value['episodes']):
        if index>=len(plan) or any(record[key]!=child for key,child in plan[index].items()):
            raise ValueError('Learner collection layout identity differs')
        if record.get('directory')!=record['episode_id'] or record.get('layout_id')!=f"{record['seed']}:{record['family']}":
            raise ValueError('Learner collection directory/layout identity differs')
        directory=path.parent/record['episode_id']
        if json.loads((directory/'episode.json').read_text())!=record:
            raise ValueError('Learner episode metadata differs from manifest')
        for name in ('arrays.npz','labels.json','disturbances.json'):
            if file_hash(directory/name)!=record['files'][name]['sha256']:
                raise ValueError('Learner correction file hash differs')
        with np.load(directory/'arrays.npz',allow_pickle=False) as data:
            from .velocity_collection import SHAPES
            shapes={**SHAPES,'learner_actions':(3,)}
            if set(data.files)!=set(shapes): raise ValueError('Learner correction array keys differ')
            n=record['n']
            if type(n) is not int or not 0<=n<=1200: raise ValueError('Invalid learner episode length')
            for name,tail in shapes.items():
                if data[name].shape!=(n,*tail) or not np.isfinite(data[name]).all():
                    raise ValueError(f'Invalid learner correction array {name}')
            for name in ('behavior_actor','eligible_for_training','terminal','disturbance_applied'):
                if data[name].dtype!=np.bool_: raise ValueError('Learner masks must be boolean')
            if data['frames'].dtype!=np.uint8: raise ValueError('Learner frames must be uint8')
            if n and (np.any(data['terminal'][:-1]) or data['timestamps'][0]!=0
                      or not np.allclose(data['timestamps'],np.arange(n)*.05,atol=1e-8,rtol=0)
                      or not np.all(np.diff(data['timestamps'])>0)
                      or not np.all(data['next_timestamps']>data['timestamps'])
                      or not np.allclose(data['next_timestamps'][:-1],data['timestamps'][1:],atol=1e-8,rtol=0)):
                raise ValueError('Learner correction episode ordering differs')
            for key in ('actions','learner_actions','actual_applied_actions'):
                if n and np.max(np.abs(data[key]))>1.000001: raise ValueError('Learner action bounds differ')
            window=record.get('actor_window_seconds',[2.,3.])
            expected=(data['timestamps']>=window[0]-1e-8)&(data['timestamps']<window[1]-1e-8)
            if not np.array_equal(data['behavior_actor'],expected): raise ValueError('Learner command window differs')
            executed=np.where(expected[:,None],data['learner_actions'],data['actions'])
            if (not np.array_equal(data['applied_actions'],data['actual_applied_actions'])
                    or not np.allclose(data['actual_applied_actions'],executed,atol=1e-6,rtol=0)):
                raise ValueError('Causal learner/expert executed actions differ')
            labels=json.loads((directory/'labels.json').read_text())
            if len(labels) not in (n,n+1) or any(row.get('valid') is not True
                    or row.get('status',{}).get('valid') is not True
                    or row.get('transition_executed') is not True or row.get('step')!=i
                    or abs(float(row['timestamp'])-float(data['timestamps'][i]))>1e-8
                    or row.get('label_policy')!='velocity_geometry_expert'
                    or row.get('behavior_policy')!=('velocity_learner' if expected[i] else 'velocity_geometry_expert')
                    for i,row in enumerate(labels[:n])):
                raise ValueError('Learner causal expert labels differ')
            if len(labels)>n and (labels[-1].get('transition_executed') is not False
                                  or labels[-1].get('valid') is not False or labels[-1].get('step')!=n):
                raise ValueError('Invalid learner terminal label differs')
            if len(labels)>n:
                origin=np.asarray(labels[-1].get('origin_state'))
                stamp=float(data['next_timestamps'][-1]) if n else 0.
                if origin.shape!=(13,) or not np.isfinite(origin).all() or abs(float(labels[-1]['timestamp'])-stamp)>1e-8:
                    raise ValueError('Invalid learner origin provenance differs')
            if json.loads((directory/'disturbances.json').read_text()) or not data['disturbance_applied'].all():
                raise ValueError('Unexpected disturbance in learner roll-in')
            out=record['outcome'];eligible=record.get('eligible_for_training') is True
            success=bool(n and out.get('success') is True and out.get('terminated') is True
                and not any(out.get(k) for k in ('collision','out_of_bounds','altitude_violation','truncated','error','wall_budget_reached'))
                and expected.any() and data['next_timestamps'][-1]>=window[1]-1e-8
                and np.any(data['timestamps']>=window[1]-1e-8) and data['terminal'][-1]
                and len(labels)==n)
            if eligible!=success or out.get('eligible_for_training') is not eligible:
                raise ValueError('Learner recovery success/eligibility differs')
            if not np.all(data['eligible_for_training']==eligible):
                raise ValueError('Failed learner flight must retain an entirely false eligibility mask')
            if require_complete and not eligible: raise ValueError('Learner correction episode is ineligible')
    if profile==WINDOW_PROFILE and value.get('eligibility_summary')!=rejection_summary(value['episodes']):
        raise ValueError('Learner rejection counts/reasons differ')
    return value


def validated_eligible_records(path, *, expected_source_hashes=None, min_eligible=16):
    """Preserve all 32 raw attempts; qualify only complete successful whole flights."""
    if type(min_eligible) is not int or not 16<=min_eligible<=32:
        raise ValueError('Learner subset minimum must remain within 16..32')
    value=validate_manifest(path,require_complete=False,expected_source_hashes=expected_source_hashes)
    if (value['collection'].get('profile')!=WINDOW_PROFILE or len(value['episodes'])!=32
            or value.get('status') not in ('complete','failed')):
        raise ValueError('Eligible subset requires all 32 registered attempts')
    records=[r for r in value['episodes'] if r['eligible_for_training']]
    families={r['family'] for r in registered_plan(WINDOW_PROFILE)}
    if len(records)<min_eligible or {r['family'] for r in records}!=families:
        raise ValueError('Learner subset requires >=16 eligible flights and all eight families')
    return records


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',required=True)
    parser.add_argument('--learner-checkpoint',required=True)
    parser.add_argument('--wall-seconds',type=float,default=900.)
    parser.add_argument('--profile',choices=('early-v1',WINDOW_PROFILE),default='early-v1')
    args=parser.parse_args()
    result=collect(args.output,args.learner_checkpoint,wall_seconds=args.wall_seconds,profile=args.profile)
    print(json.dumps({'status':result['status'],'episodes':len(result['episodes'])}))
    return 0 if result['status']=='complete' else 1

if __name__=='__main__': raise SystemExit(main())
