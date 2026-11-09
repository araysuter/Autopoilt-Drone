"""All-twenty-family braking/reverse expert and guarded DAgger collection.

The parent student drives only a bounded, safety-guarded prefix. Current-state
qualified expert targets are recorded before every action, including that prefix.
Raw simulator geometry/teacher diagnostics never enter the actor input mapping.
Failed flights remain in their registered position and fail dataset eligibility.
"""
from __future__ import annotations
import argparse
import json
import math
import os
from pathlib import Path
import shutil
import time
import numpy as np
from .attitude_collection import atomic_json, file_hash
from .scene_suite import DIVERSE_FAMILIES
from .velocity_collection import _json_value
from .slam96_collection import SOURCE_FILES as PREVIOUS_SOURCES, _inputs

MODEL_CONTRACT='recovery224-map3x96-gru512-localstate13-bodyxyyaw20hz-v2'
SCHEMA='recovery96-all20-guarded-dagger-v3'
PARENT_CONTRACT='slam224-map3x96-gru512-localstate13-bodyxyyaw20hz-v1'
PARENT_SHA256='2f7e58bdebebb59655b5cd71d85fd49838e25a478ef44b280975ac132ef7344f'
SCENARIOS=('baseline','near-goal-overshoot','cross-track-late-correction','dagger')
FINAL_RESERVED_NAMESPACE=(1870000,1880000)
SOURCE_FILES=tuple(sorted(set(PREVIOUS_SOURCES+('recovery96_collection.py','recovery96_env.py',
    'recovery96_model.py'))))
SHAPES=dict(frames=(224,224,3),state=(13,),maps=(3,96,96),actions=(3,),executed_actions=(3,),
    behavior_student=(),timestamps=(),next_timestamps=(),terminal=(),teacher_valid=(),
    critical=(),recovery=(),goal_capture=())
DTYPES={key:(np.uint8 if key in ('frames','maps') else np.float64 if 'timestamps' in key
             else np.float32 if key in ('state','actions','executed_actions') else np.bool_)
        for key in SHAPES}
MAX_CACHE_BYTES=20*1024**3
CACHE_BYTES_PER_FRAME=224*224*3+3*96*96+16*4+3
COVERAGE_MINIMUMS=dict(reverse=1,braking=1,stop=10,goal_behind=1)
DAGGER_LAUNCH_CONTRACT='same-layout-goal3m-canonical-route3to5m-clearance-gtpoint70-v1'
DAGGER_MIN_GOAL_DISTANCE_M=3.
DAGGER_MAX_ROUTE_COST_M=5.


def flight_plan(split):
    if split not in ('train','validation','development','final'): raise ValueError('Unregistered split')
    start=dict(train=1840000,validation=1850000,development=1860000,final=1870000)[split]
    layouts=40 if split=='train' else 20
    scenarios=SCENARIOS if split in ('train','validation') else SCENARIOS[:3]
    return [dict(episode_id=f'{split}-{i:02d}-{scenario}',seed=start+i,family=DIVERSE_FAMILIES[i%20],
                 layout_id=f'{start+i}:{DIVERSE_FAMILIES[i%20]}',scenario=scenario)
            for i in range(layouts) for scenario in scenarios]


plan=flight_plan


def source_identity():
    return {name:file_hash(Path(__file__).with_name(name)) for name in SOURCE_FILES}


def coverage(arrays):
    action=arrays['actions']; state=arrays['state']
    speed=np.linalg.norm(state[:,3:5],axis=1)
    return dict(reverse=int(np.sum(action[:,0]<-.1)),
        braking=int(np.sum((speed>.1)&(np.sum(action[:,:2]*state[:,3:5],axis=1)<-.02))),
        stop=int(np.sum(np.linalg.norm(action[:,:2],axis=1)<.1)),
        goal_behind=int(np.sum(state[:,0]<-.05)))


def family_coverage(rows):
    return {family:{key:sum(row['coverage'][key] for row in rows if row['family']==family)
                    for key in COVERAGE_MINIMUMS} for family in DIVERSE_FAMILIES}


def _save_manifest(output,value):
    value['total_frames']=sum(row['n'] for row in value['episodes'])
    value['independent_layouts']=len({row['layout_id'] for row in value['episodes']})
    value['training_cache_bytes_estimate']=value['total_frames']*CACHE_BYTES_PER_FRAME
    value['family_coverage']=family_coverage(value['episodes'])
    atomic_json(output/'manifest.json',value)
    atomic_json(output/'manifest.sha256.json',dict(sha256=file_hash(output/'manifest.json')))


class FrozenStudent:
    """Pinned previous policy, strict MPS, used only for DAgger behavior."""
    def __init__(self,checkpoint,sha256):
        import torch
        from .velocity_training import strict_mps
        from .slam96_model import SlamVelocityPolicy
        strict_mps()
        checkpoint=Path(checkpoint)
        if (not isinstance(sha256,str) or len(sha256)!=64 or any(c not in '0123456789abcdef' for c in sha256)
                or file_hash(checkpoint)!=sha256): raise ValueError('Parent student hash differs')
        saved=torch.load(checkpoint,map_location='cpu',weights_only=False)
        if (saved.get('trained') is not True or (type(saved.get('epoch')) is not int or saved['epoch']<1)
                or saved.get('metadata',{}).get('model_contract')!=PARENT_CONTRACT
                or saved.get('identity',{}).get('map_mode')!='visible'):
            raise ValueError('Trained registered map96 student required')
        self.model=SlamVelocityPolicy().to('mps')
        self.model.load_state_dict(saved['model'],strict=True)
        self.model.eval()
        if any(not torch.isfinite(p).all().item() for p in self.model.parameters()):
            raise ValueError('Nonfinite parent student parameters')
        self.identity=dict(sha256=sha256,epoch=saved['epoch'],model_contract=PARENT_CONTRACT,trained=True)
        self.reset()
    def reset(self): self.hidden=self.model.initial_state(1)
    def __call__(self,inputs):
        import torch
        with torch.inference_mode():
            action,self.hidden=self.model(torch.from_numpy(inputs['frames'][None]).to('mps'),
                torch.from_numpy(inputs['state'][None]).to('mps'),
                torch.from_numpy(inputs['maps'][None].astype(np.float32)).to('mps'),self.hidden)
            return action[0].detach().cpu().numpy()


def dagger_launch_diagnostics(env,expert):
    """Privileged registration checks only; never part of the student mapping.

    Remaining canonical route length bounds the expert takeover task, unlike
    compressed route indices or one arbitrarily long segment's midpoint.
    """
    distance=float(np.linalg.norm(np.asarray(env.goal[:2])-np.asarray(env.raw[:2])))
    clearance=float(env.teacher_clearance())
    try:
        _,status=expert.action()
    except ValueError as exc:
        status=dict(valid=False,reason=str(exc))
    cost=status.get('routecost_m')
    cost=float(cost) if cost is not None else None
    valid=bool(status.get('valid') is True and math.isfinite(distance) and distance>=DAGGER_MIN_GOAL_DISTANCE_M
        and math.isfinite(clearance) and clearance>.70 and cost is not None and math.isfinite(cost)
        and DAGGER_MIN_GOAL_DISTANCE_M<=cost<=DAGGER_MAX_ROUTE_COST_M)
    return dict(contract=DAGGER_LAUNCH_CONTRACT,valid=valid,physical_goal_distance_m=distance,
        canonical_routecost_m=cost,teacher_clearance_m=clearance,initial_teacher_status=_json_value(status),
        privileged_diagnostics_only=True)


def _episode(env,expert,*,scenario,student,deadline,max_steps,clock=time.monotonic):
    columns={key:[] for key in SHAPES}; labels=[]; events=[]
    obs=env._observation()
    info={}; error=None; terminated=truncated=wall=False
    takeover=scenario!='dagger'
    launch=None
    if not takeover:
        launch=dagger_launch_diagnostics(env,expert)
        if not launch['valid']:
            arrays,labels,events,outcome=_failed_episode('invalid_dagger_launch: bounded remaining route/goal/clearance required')
            outcome['dagger_launch']=launch
            return arrays,labels,events,outcome
        student.reset()
    for index in range(max_steps):
        if clock()>=deadline:
            wall=True; break
        inputs=_inputs(obs)
        timestamp=float(obs['timestamp'])
        clearance=float(env.teacher_clearance())
        if not math.isfinite(clearance): raise ValueError('Nonfinite safety clearance')
        try:
            target,status=expert.action()
            target=np.asarray(target,dtype=np.float32)
            valid=(status.get('valid') is True and target.shape==(3,) and np.isfinite(target).all()
                   and np.all(np.abs(target)<=1.000001))
        except ValueError as exc:
            target,status,valid=np.zeros(3,np.float32),dict(valid=False,reason=str(exc)),False
        label=dict(step=index,timestamp=timestamp,valid=bool(valid),status=_json_value(status),
            transition_executed=False,label_policy='recovery_velocity_geometry_expert',
            teacher_clearance_m=clearance,privileged_diagnostics_only=True)
        labels.append(label)
        if not valid:
            error='invalid_expert_origin'; label['raw_action']=_json_value(target); break
        # A .70 m guard leaves >.60 m even after one max-speed 50 ms step.
        if not takeover and (index>=40 or clearance<=.70 or np.linalg.norm(inputs['state'][:2])<.5):
            takeover=True
            events.append(dict(step=index,timestamp=timestamp,kind='expert_takeover',
                reason='prefix_cap' if index>=40 else 'clearance_guard' if clearance<=.70 else 'goal_capture_guard'))
        behavior_student=not takeover
        try:
            requested=np.asarray(student(inputs) if behavior_student else target,dtype=np.float32)
            if requested.shape!=(3,) or not np.isfinite(requested).all() or np.any(np.abs(requested)>1.000001):
                raise ValueError('Invalid behavior action')
        except (ValueError,RuntimeError) as exc:
            error=f'invalid_student_action: {exc}'; break
        following,_,terminated,truncated,info=env.step(requested)
        executed=np.asarray(info.get('applied_action',requested),dtype=np.float32)
        if executed.shape!=(3,) or not np.isfinite(executed).all(): raise ValueError('Invalid executed action')
        state=inputs['state']; distance=float(np.linalg.norm(state[:2]))
        values={**inputs,'actions':target.copy(),'executed_actions':executed.copy(),
            'behavior_student':behavior_student,'timestamps':timestamp,'next_timestamps':float(following['timestamp']),
            'terminal':bool(terminated or truncated),'teacher_valid':True,
            'critical':bool(clearance<=1. or distance<=1.5 or state[0]<-.05),
            'recovery':bool(scenario!='baseline' or state[0]<-.05),
            'goal_capture':bool(distance<=1.5)}
        for key in columns: columns[key].append(values[key])
        label.update(transition_executed=True,behavior_policy='pinned_parent_student' if behavior_student
                     else 'recovery_velocity_geometry_expert',requested_behavior_action=requested.tolist())
        obs=following
        if terminated or truncated: break
    arrays={key:np.asarray(value,dtype=DTYPES[key]).reshape((-1,*SHAPES[key])) for key,value in columns.items()}
    student_steps=int(arrays['behavior_student'].sum())
    eligible=bool(len(arrays['actions']) and info.get('success') and terminated and not truncated and not wall
        and not error and not any(info.get(key) for key in ('collision','out_of_bounds','altitude_violation'))
        and math.isfinite(float(info.get('distance',float('inf')))) and info.get('distance',float('inf'))<.22
        and math.isfinite(float(info.get('horizontal_speed',float('inf')))) and info.get('horizontal_speed',float('inf'))<.08
        and info.get('goal_hold_steps',0)>=20
        and (scenario!='dagger' or (student_steps>0 and takeover)))
    outcome={key:_json_value(info.get(key)) for key in ('success','collision','out_of_bounds','altitude_violation',
              'distance','horizontal_speed','goal_hold_steps')}
    outcome.update(terminated=bool(terminated),truncated=bool(truncated),wall_budget_reached=wall,error=error,
                   student_steps=student_steps,expert_takeover=bool(takeover),eligible_for_training=eligible,dagger_launch=launch)
    return arrays,labels,events,outcome


def _failed_episode(error):
    arrays={key:np.empty((0,*shape),dtype=DTYPES[key]) for key,shape in SHAPES.items()}
    labels=[dict(step=0,timestamp=0.,valid=False,status=dict(valid=False,reason=str(error)),
                 transition_executed=False,label_policy='recovery_velocity_geometry_expert',
                 privileged_diagnostics_only=True)]
    outcome=dict(success=False,collision=False,out_of_bounds=False,altitude_violation=False,
        distance=None,horizontal_speed=None,goal_hold_steps=0,terminated=False,truncated=False,
        wall_budget_reached=False,error=f'initialization_failure: {error}',student_steps=0,
        expert_takeover=False,eligible_for_training=False)
    return arrays,labels,[],outcome


def validate_episode_arrays(raw):
    if set(raw)!=set(SHAPES): raise ValueError('Recovery array keys differ')
    n=len(raw['actions'])
    for key,shape in SHAPES.items():
        array=np.asarray(raw[key])
        if array.shape!=(n,*shape) or array.dtype!=DTYPES[key] or not np.isfinite(array).all():
            raise ValueError(f'Invalid recovery array {key}')
    if not np.isin(raw['maps'],(0,1)).all() or np.any(raw['maps'][:,0]&raw['maps'][:,1]):
        raise ValueError('Invalid binary occupied/free map')
    if n:
        duration=raw['next_timestamps']-raw['timestamps']
        if (not raw['teacher_valid'].all() or raw['terminal'][:-1].any()
            or np.any(np.abs(raw['actions'])>1.000001) or np.any(np.abs(raw['executed_actions'])>1.000001)
            or abs(raw['timestamps'][0])>1e-8 or np.any(duration<=0) or np.any(duration>.05+1e-8)
            or not np.allclose(duration[:-1],.05,rtol=0,atol=1e-8)
            or (not raw['terminal'][-1] and abs(duration[-1]-.05)>1e-8)
            or not np.allclose(raw['next_timestamps'][:-1],raw['timestamps'][1:],rtol=0,atol=1e-8)):
            raise ValueError('Recovery action/time/terminal contract differs')
        if raw['behavior_student'].any():
            prefix=int(raw['behavior_student'].sum())
            if prefix>40 or not raw['behavior_student'][:prefix].all() or raw['behavior_student'][prefix:].any():
                raise ValueError('Student behavior must be one bounded prefix')
    return n


def _write_episode(output,item,arrays,labels,events,outcome):
    directory=output/item['episode_id']; directory.mkdir()
    np.savez_compressed(directory/'arrays.tmp.npz',**arrays)
    os.replace(directory/'arrays.tmp.npz',directory/'arrays.npz')
    atomic_json(directory/'labels.json',labels); atomic_json(directory/'events.json',events)
    row={**item,'directory':item['episode_id'],'n':len(arrays['actions']),'outcome':outcome,
        'coverage':coverage(arrays),'eligible_for_training':outcome['eligible_for_training'],
        'files':{name:dict(sha256=file_hash(directory/name)) for name in ('arrays.npz','labels.json','events.json')}}
    atomic_json(directory/'episode.json',row)
    return row


def _check_episode(root,row,require_eligible):
    if row['directory']!=row['episode_id'] or Path(row['episode_id']).name!=row['episode_id']:
        raise ValueError('Unsafe episode directory')
    directory=root/row['directory']
    if json.loads((directory/'episode.json').read_text())!=row: raise ValueError('Episode record differs')
    for name in ('arrays.npz','labels.json','events.json'):
        if file_hash(directory/name)!=row['files'][name]['sha256']: raise ValueError('Episode hash differs')
    with np.load(directory/'arrays.npz',allow_pickle=False) as archive:
        raw={key:archive[key] for key in archive.files}
    n=validate_episode_arrays(raw)
    if n!=row['n'] or coverage(raw)!=row['coverage']: raise ValueError('Episode count/coverage differs')
    limit=1200 if row['scenario']=='baseline' else 400
    if n>limit: raise ValueError('Flight step budget differs')
    labels=json.loads((directory/'labels.json').read_text())
    executed=[r for r in labels if r.get('transition_executed')]
    if len(executed)!=n: raise ValueError('Expert label count differs')
    for i,label in enumerate(executed):
        student=bool(raw['behavior_student'][i])
        if (label.get('step')!=i or label.get('valid') is not True or label.get('status',{}).get('valid') is not True
            or abs(label['timestamp']-raw['timestamps'][i])>1e-8
            or label.get('label_policy')!='recovery_velocity_geometry_expert'
            or label.get('behavior_policy')!=('pinned_parent_student' if student else 'recovery_velocity_geometry_expert')
            or (student and label.get('teacher_clearance_m',0)<=.70)
            or not np.allclose(label['requested_behavior_action'],raw['executed_actions'][i],rtol=0,atol=1e-6)):
            raise ValueError('Causal teacher/behavior provenance differs')
    if row['scenario']!='dagger' and raw['behavior_student'].any(): raise ValueError('Non-DAgger student behavior')
    if not np.allclose(raw['actions'][~raw['behavior_student']],raw['executed_actions'][~raw['behavior_student']],rtol=0,atol=1e-6):
        raise ValueError('Expert target/behavior differs')
    events=json.loads((directory/'events.json').read_text())
    if row['scenario']!='dagger' and events: raise ValueError('Unexpected takeover')
    if require_eligible and row.get('eligible_for_training') is not True: raise ValueError('Ineligible recovery flight')
    if row.get('eligible_for_training') is True:
        outcome=row['outcome']; student_steps=int(raw['behavior_student'].sum())
        if (not n or len(labels)!=n or outcome.get('success') is not True or outcome.get('terminated') is not True
            or outcome.get('eligible_for_training') is not True or not raw['terminal'][-1]
            or any(outcome.get(k) for k in ('collision','out_of_bounds','altitude_violation','truncated','error','wall_budget_reached'))
            or outcome.get('distance') is None or not math.isfinite(outcome['distance']) or outcome['distance']>=.22
            or outcome.get('horizontal_speed') is None or not math.isfinite(outcome['horizontal_speed']) or outcome['horizontal_speed']>=.08
            or outcome.get('goal_hold_steps',0)<20
            or outcome.get('student_steps')!=student_steps):
            raise ValueError('Recovery terminal qualification differs')
        if row['scenario']=='dagger':
            launch=outcome.get('dagger_launch',{})
            if (launch.get('contract')!=DAGGER_LAUNCH_CONTRACT or launch.get('valid') is not True
                or launch.get('initial_teacher_status',{}).get('valid') is not True
                or not math.isfinite(launch.get('physical_goal_distance_m',float('nan')))
                or launch['physical_goal_distance_m']<DAGGER_MIN_GOAL_DISTANCE_M
                or not math.isfinite(launch.get('canonical_routecost_m',float('nan')))
                or not DAGGER_MIN_GOAL_DISTANCE_M<=launch['canonical_routecost_m']<=DAGGER_MAX_ROUTE_COST_M
                or not math.isfinite(launch.get('teacher_clearance_m',float('nan')))
                or launch['teacher_clearance_m']<=.70):
                raise ValueError('DAgger launch registration differs')
        if row['scenario']=='dagger' and (not student_steps or student_steps>=n or len(events)!=1
            or events[0].get('kind')!='expert_takeover' or events[0].get('step')!=student_steps
            or abs(events[0].get('timestamp',-1)-raw['timestamps'][student_steps])>1e-8):
            raise ValueError('Qualified DAgger takeover differs')


def validate_manifest(path,*,split=None,require_complete=True,expected_source_hashes=None,expected_student_sha256=None):
    path=Path(path)
    if path.is_dir(): path/='manifest.json'
    root=path.parent
    if file_hash(path)!=json.loads((root/'manifest.sha256.json').read_text())['sha256']:
        raise ValueError('Manifest hash differs')
    value=json.loads(path.read_text())
    if (value.get('schema')!=SCHEMA or value.get('model_contract')!=MODEL_CONTRACT
        or value.get('contract')!=MODEL_CONTRACT or value.get('split') not in ('train','validation')):
        raise ValueError('Recovery dataset contract/split differs')
    if split is not None and value['split']!=split: raise ValueError('Requested split differs')
    expected=flight_plan(value['split'])
    if value.get('registered_plan')!=expected: raise ValueError('Recovery plan differs')
    student=value.get('student_identity',{})
    if (student.get('trained') is not True or student.get('model_contract')!=PARENT_CONTRACT
        or type(student.get('epoch')) is not int or student['epoch']<1
        or not isinstance(student.get('sha256'),str) or len(student['sha256'])!=64
        or any(c not in '0123456789abcdef' for c in student['sha256'])):
        raise ValueError('Registered parent student differs')
    if expected_student_sha256 is not None and student['sha256']!=expected_student_sha256:
        raise ValueError('Pinned parent student differs')
    if not value.get('injected_dependencies') and (require_complete or value.get('environment')):
        environment=value.get('environment',{})
        if (environment.get('contract')!=MODEL_CONTRACT or environment.get('noise_profile')!='low-drift'
            or environment.get('observation_contract')!='simulated-lowdrift-vio-localgoal13-visibledepth-map3x96-v2'):
            raise ValueError('Declared recovery sensor/environment contract differs')
    if set(value['source_hashes'])!=set(SOURCE_FILES): raise ValueError('Source file set differs')
    if expected_source_hashes is not None and value['source_hashes']!=expected_source_hashes:
        raise ValueError('Pinned recovery source differs')
    for name,sha in value['source_hashes'].items():
        if file_hash(root/'source-snapshot'/name)!=sha: raise ValueError('Source snapshot differs')
    rows=value['episodes']
    for i,row in enumerate(rows):
        if i>=len(expected) or any(row.get(k)!=v for k,v in expected[i].items()):
            raise ValueError('Recovery case identity/order differs')
        _check_episode(root,row,require_complete)
    for attempt in value.get('interrupted_attempts',[]):
        at=Path(attempt['path'])
        if at.is_absolute() or '..' in at.parts or not attempt['record']['outcome'].get('wall_budget_reached'):
            raise ValueError('Invalid interrupted attempt')
        _check_episode(root/at.parent,attempt['record'],False)
    total=sum(r['n'] for r in rows)
    fc=family_coverage(rows)
    if (value.get('total_frames')!=total or value.get('training_cache_bytes_estimate')!=total*CACHE_BYTES_PER_FRAME
        or value.get('independent_layouts')!=len({r['layout_id'] for r in rows}) or value.get('family_coverage')!=fc):
        raise ValueError('Recovery aggregate counts/coverage differ')
    if require_complete and (value.get('status')!='complete' or value.get('eligible_for_training') is not True
        or value.get('injected_dependencies') or len(rows)!=len(expected) or total*CACHE_BYTES_PER_FRAME>MAX_CACHE_BYTES
        or any(counts[key]<minimum for counts in fc.values() for key,minimum in COVERAGE_MINIMUMS.items())):
        raise ValueError('Incomplete/unqualified recovery dataset or missing per-family recovery coverage')
    return value


def collect(output,split='train',wall_seconds=3600.,*,resume=False,student_checkpoint=None,
            student_sha256=PARENT_SHA256,student_policy=None,env_factory=None,expert_factory=None,
            max_episodes=None,clock=time.monotonic):
    if split not in ('train','validation'): raise ValueError('Collection only permits train/validation')
    if not math.isfinite(wall_seconds) or not 0<wall_seconds<=7200: raise ValueError('Collection wall bound <=7200 required')
    if max_episodes is not None and (type(max_episodes) is not int or max_episodes<1): raise ValueError('Invalid episode bound')
    injected=student_policy is not None or env_factory is not None or expert_factory is not None
    output=Path(output).resolve()
    if output.is_relative_to(Path('/Volumes')): raise ValueError('Collect locally; verify NAS separately before mirroring')
    if student_policy is None:
        if student_checkpoint is None: raise ValueError('Pinned student checkpoint required')
        student_policy=FrozenStudent(student_checkpoint,student_sha256)
    student_identity=student_policy.identity
    if resume:
        value=validate_manifest(output,split=split,require_complete=False,expected_source_hashes=source_identity())
        if value['student_identity']!=student_identity or value['injected_dependencies']!=injected:
            raise ValueError('Resume behavior identity differs')
        if value['status']=='complete': return value
        if value['episodes'] and value['episodes'][-1]['outcome'].get('wall_budget_reached'):
            row=value['episodes'].pop(); at=Path('interrupted-attempts')/str(len(value['interrupted_attempts']))/row['episode_id']
            (output/at).parent.mkdir(parents=True)
            shutil.move(str(output/row['directory']),str(output/at))
            value['interrupted_attempts'].append(dict(path=str(at),record=row))
    else:
        output.mkdir(parents=True,exist_ok=False); (output/'source-snapshot').mkdir()
        sources=source_identity()
        for name in sources: shutil.copyfile(Path(__file__).with_name(name),output/'source-snapshot'/name)
        value=dict(schema=SCHEMA,contract=MODEL_CONTRACT,model_contract=MODEL_CONTRACT,split=split,
            registered_plan=flight_plan(split),source_hashes=sources,student_identity=student_identity,
            injected_dependencies=injected,simulator_only=True,episodes=[],interrupted_attempts=[],
            collection=dict(student_inputs=['frame','state','map'],label_timing='preaction_actual_state',
                dagger='bounded pinned parent student prefix then qualified expert full completion',
                student_prefix_max_steps=40,student_clearance_guard_m=.70,
                dagger_launch_contract=DAGGER_LAUNCH_CONTRACT,dagger_min_goal_distance_m=DAGGER_MIN_GOAL_DISTANCE_M,
                dagger_max_canonical_routecost_m=DAGGER_MAX_ROUTE_COST_M,
                baseline_max_steps=1200,recovery_max_steps=400,
                coverage_minimums=COVERAGE_MINIMUMS,cache_bytes_per_frame=CACHE_BYTES_PER_FRAME,
                maximum_combined_training_cache_bytes=MAX_CACHE_BYTES,
                development_namespace=[1860000,1870000],final_reserved_namespace=list(FINAL_RESERVED_NAMESPACE)))
    value.update(status='collecting',eligible_for_training=False); value.pop('error',None)
    _save_manifest(output,value)
    if env_factory is None or expert_factory is None:
        from .recovery96_env import RecoveryEnv,RecoveryExpert
        env_factory=env_factory or RecoveryEnv; expert_factory=expert_factory or RecoveryExpert
    deadline=clock()+wall_seconds; collected=0
    try:
        for item in flight_plan(split)[len(value['episodes']):]:
            if clock()>=deadline or (max_episodes is not None and collected>=max_episodes): break
            max_steps=1200 if item['scenario']=='baseline' else 400
            env=env_factory(max_steps=max_steps)
            try:
                try:
                    env.reset(seed=item['seed'],family=item['family'],scenario=item['scenario'])
                except ValueError as exc:
                    arrays,labels,events,outcome=_failed_episode(exc)
                else:
                    settings=_json_value(env.settings())
                    if value.get('environment',settings)!=settings: raise ValueError('Recovery environment settings changed')
                    value['environment']=settings
                    arrays,labels,events,outcome=_episode(env,expert_factory(env),scenario=item['scenario'],
                        student=student_policy,deadline=deadline,max_steps=max_steps,clock=clock)
                    outcome['initial_scenario']=_json_value(getattr(env,'initial_scenario',{}))
            finally: env.close()
            row=_write_episode(output,item,arrays,labels,events,outcome)
            value['episodes'].append(row); collected+=1; _save_manifest(output,value)
            print(json.dumps({k:row[k] for k in ('episode_id','n','eligible_for_training','coverage')}),flush=True)
            if outcome['wall_budget_reached']: break
        full=len(value['episodes'])==len(flight_plan(split))
        fc=family_coverage(value['episodes'])
        qualified=bool(full and not injected and all(r['eligible_for_training'] for r in value['episodes'])
            and all(counts[key]>=minimum for counts in fc.values() for key,minimum in COVERAGE_MINIMUMS.items())
            and sum(r['n'] for r in value['episodes'])*CACHE_BYTES_PER_FRAME<=MAX_CACHE_BYTES)
        if source_identity()!=value['source_hashes']: raise ValueError('Recovery source changed during collection')
        value.update(status='complete' if qualified else 'failed' if full else 'incomplete',eligible_for_training=qualified)
    except Exception as exc:
        value.update(status='failed',eligible_for_training=False,error=f'{type(exc).__name__}: {exc}')
        raise
    finally: _save_manifest(output,value)
    validate_manifest(output,require_complete=False)
    return value


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--split',choices=['train','validation'],default='train')
    parser.add_argument('--wall-seconds',type=float,default=3600.)
    parser.add_argument('--student-checkpoint',type=Path,required=True)
    parser.add_argument('--student-sha256',default=PARENT_SHA256)
    parser.add_argument('--resume',action='store_true'); parser.add_argument('--max-episodes',type=int)
    args=parser.parse_args()
    result=collect(args.output,args.split,args.wall_seconds,resume=args.resume,student_checkpoint=args.student_checkpoint,
        student_sha256=args.student_sha256,max_episodes=args.max_episodes)
    print(json.dumps({k:result[k] for k in ('status','total_frames','training_cache_bytes_estimate','family_coverage')}))
    return 0 if result['status']=='complete' else 2

if __name__=='__main__': raise SystemExit(main())
