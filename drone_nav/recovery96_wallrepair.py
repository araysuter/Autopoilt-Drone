"""Full-history controlled wall drift and momentum-aware expert repair.

CPU collection only. Scripted disturbances are not model-driven DAgger. The
model's RGB/map/state and velocity-action contracts are unchanged; simulator
geometry is privileged teacher/experiment provenance, never a policy input.
"""
from __future__ import annotations
import argparse
import json
import math
from pathlib import Path
import shutil
import time
import numpy as np
from .attitude_collection import atomic_json, file_hash
from .scene_suite import DIVERSE_FAMILIES
from .slam96_collection import _inputs
from .velocity_collection import _json_value
from .recovery96_collection import (MODEL_CONTRACT,SHAPES as BASE_SHAPES,DTYPES as BASE_DTYPES,
    SOURCE_FILES as BASE_SOURCES,_write_episode,validate_episode_arrays as validate_base_arrays)
from .recovery96_env import RecoveryExpert
from .velocity_control import world_to_heading,heading_to_world,normalized_velocity_action,segment_aabb_clearance

SCHEMA='recovery96-fullhistory-scripted-wall-repair-v3'
SCENARIO='full-route-wall-drift-repair'
TEACHER='closing-clearance-and-momentum-aware-recovery-expert-v2'
SCRIPTED='registered_toward_obstacle_velocity_pulse'
SOURCE_FILES=tuple(sorted(set(BASE_SOURCES+('recovery96_wallrepair.py',))))
SHAPES={**BASE_SHAPES,'behavior_scripted':()}
DTYPES={**BASE_DTYPES,'behavior_scripted':np.bool_}
MAX_STEPS=1200
MAX_PULSE_STEPS=16
PULSE_SPEED=.45
RELEASE_CLEARANCE=.80


def flight_plan(split):
    if split not in ('train','validation'):raise ValueError('Wall repair only permits fresh train/validation')
    start={'train':1920000,'validation':1930000}[split]
    return [dict(episode_id=f'{split}-{i:02d}-wall-repair',seed=start+i,family=family,
                 layout_id=f'{start+i}:{family}',scenario=SCENARIO)
            for i,family in enumerate(DIVERSE_FAMILIES)]


def source_identity():
    return {name:file_hash(Path(__file__).with_name(name)) for name in SOURCE_FILES}


def nearest_obstacle(scene,xy):
    xy=np.asarray(xy,dtype=float)
    candidates=[]
    for o in scene.obstacles:
        target=np.clip(xy,[o.x-o.half_x,o.y-o.half_y],[o.x+o.half_x,o.y+o.half_y])
        candidates.append((float(np.linalg.norm(target-xy)),target,o))
    return min(candidates,key=lambda item:item[0])


class WallRecoveryExpert(RecoveryExpert):
    """One state-based teacher rule throughout; no hidden intervention-mode target."""
    def action(self):
        action,status=super().action()
        env=self.env
        if np.linalg.norm(env.goal[:2]-env.raw[:2])<=1.2:
            return action,{**status,'velocity_teacher_contract':TEACHER,'wall_mode':'goal_capture'}
        clearance,nearest,_=nearest_obstacle(env.scene,env.raw[:2])
        desired=np.asarray(action[:2],dtype=float)*.55
        speed=float(np.linalg.norm(desired))
        velocity=world_to_heading(env.raw[10:12],env.raw[9])
        mode='nominal_route'
        if clearance<1.3 and speed>1e-9:
            direction=desired/speed
            closing=float(env.raw[10:12]@(nearest-env.raw[:2])/max(clearance,1e-9))
            # Mere proximity while travelling parallel to a wall does not need
            # a permanent speed penalty. Slow when momentum closes clearance.
            cap=float(np.clip(.25+.75*(clearance-.55),.25,.55)) if closing>.08 else .55
            lateral=velocity-direction*float(velocity@direction)
            desired=direction*min(speed,cap)-.7*lateral
            mode='clearance_speed_and_lateral_damping'
            # Conservative short-horizon momentum diagnostic, teacher only.
            endpoint=env.raw[:2]+env.raw[10:12]*.6
            predicted=min(segment_aabb_clearance(env.raw[:2],endpoint,o) for o in env.scene.obstacles)
            if predicted<min(.45,clearance-.02) and np.linalg.norm(velocity)>.12:
                desired=-.4*velocity
                mode='predictive_momentum_brake'
            # While cancelling momentum, do not simultaneously demand a fast
            # new tangent direction. This rule uses only current state.
            braking=float(desired@velocity)<-.02 and np.linalg.norm(velocity)>.1
            limit=.25 if braking else .55
            norm=float(np.linalg.norm(desired));desired*=min(1.,limit/max(norm,1e-9))
        result=normalized_velocity_action(np.r_[desired,float(action[2])*.8])
        return result,{**status,'velocity_teacher_contract':TEACHER,'wall_mode':mode,
                       'teacher_obstacle_clearance_m':clearance,'privileged_teacher_only':True}


def validate_arrays(raw):
    if set(raw)!=set(SHAPES):raise ValueError('Wall-repair array keys differ')
    n=validate_base_arrays({k:raw[k] for k in BASE_SHAPES})
    mask=raw['behavior_scripted']
    if mask.dtype!=np.bool_ or mask.shape!=(n,) or raw['behavior_student'].any() or n>MAX_STEPS:
        raise ValueError('Wall behavior attribution or step bound differs')
    selected=np.flatnonzero(mask)
    if len(selected)>MAX_PULSE_STEPS or (len(selected) and np.any(np.diff(selected)!=1)):
        raise ValueError('Expected one contiguous bounded wall pulse')
    if not np.allclose(raw['actions'][~mask],raw['executed_actions'][~mask],rtol=0,atol=1e-6):
        raise ValueError('Expert target/execution differs outside pulse')
    return n


def coverage(raw):
    state=raw['state']; action=raw['actions']
    far=np.linalg.norm(state[:,:2],axis=1)>1.5
    speed=np.linalg.norm(state[:,3:5],axis=1)
    braking=(speed>.1)&(np.sum(action[:,:2]*state[:,3:5],axis=1)<-.02)
    repair=raw['recovery']&~raw['behavior_scripted']
    slow=np.linalg.norm(action[:,:2],axis=1)*.55<.30
    return dict(far_active_braking_frames=int((far&braking).sum()),
                far_slow_target_frames=int((far&slow).sum()),
                executed_repair_braking_frames=int((far&braking&repair).sum()),
                executed_repair_slow_frames=int((far&slow&repair).sum()),
                scripted_correction_frames=int((raw['behavior_scripted']&
                    (np.linalg.norm(raw['actions']-raw['executed_actions'],axis=1)>.15)).sum()))


def collect_episode(env,expert,deadline,clock=time.monotonic):
    columns={k:[] for k in SHAPES};labels=[];events=[]
    obs=env._observation();phase='approach';pulse=0;world_command=None
    terminated=truncated=wall=False;info={};error=None
    for step in range(MAX_STEPS):
        if clock()>=deadline:wall=True;break
        inputs=_inputs(obs);stamp=float(obs['timestamp'])
        clearance,toward,_=nearest_obstacle(env.scene,env.raw[:2])
        distance=float(np.linalg.norm(env.goal[:2]-env.raw[:2]))
        try:
            target,status=expert.action();target=np.asarray(target,np.float32)
            if status.get('valid') is not True or target.shape!=(3,) or not np.isfinite(target).all() or np.any(np.abs(target)>1.000001):
                raise ValueError('Invalid wall expert action')
        except ValueError as exc:error=f'invalid_teacher: {exc}';break
        if phase=='approach' and step>=40 and distance>3 and .90<=clearance<=1.20:
            phase='pulse';direction=toward-env.raw[:2]
            world_command=PULSE_SPEED*direction/np.linalg.norm(direction)
            events.append(dict(kind='scripted_wall_drift_begin',step=step,timestamp=stamp,
                               clearance_m=clearance,world_command_xy=world_command.tolist(),
                               start_xy=env.raw[:2].tolist(),nearest_point_xy=toward.tolist()))
        if phase=='pulse' and (pulse>=MAX_PULSE_STEPS or clearance<=RELEASE_CLEARANCE):
            phase='repair'
            events.append(dict(kind='expert_wall_repair_begin',step=step,timestamp=stamp,
                               clearance_m=clearance,reason='clearance_guard' if clearance<=RELEASE_CLEARANCE else 'pulse_cap'))
        scripted=phase=='pulse'
        requested=normalized_velocity_action(np.r_[world_to_heading(world_command,env.raw[9]),0.]) if scripted else target
        preaction_yaw=float(env.raw[9])
        following,_,terminated,truncated,info=env.step(requested)
        observed=float(np.linalg.norm(inputs['state'][:2]))
        values={**inputs,'actions':target.copy(),'executed_actions':np.asarray(info['applied_action'],np.float32),
                'behavior_student':False,'behavior_scripted':scripted,'timestamps':stamp,
                'next_timestamps':float(following['timestamp']),'terminal':bool(terminated or truncated),
                'teacher_valid':True,'critical':bool(clearance<=1.3 or observed<=1.5),
                'recovery':phase!='approach','goal_capture':observed<=1.5}
        for key in columns:columns[key].append(values[key])
        labels.append(dict(step=step,timestamp=stamp,valid=True,status=_json_value(status),
                           transition_executed=True,label_policy=TEACHER,behavior_policy=SCRIPTED if scripted else TEACHER,
                           phase=phase,requested_behavior_action=requested.tolist(),actual_goal_distance_m=distance,
                           obstacle_clearance_m=clearance,preaction_yaw=preaction_yaw,privileged_diagnostics_only=True))
        pulse+=int(scripted);obs=following
        if terminated or truncated:break
    raw={k:np.asarray(v,dtype=DTYPES[k]).reshape((-1,*SHAPES[k])) for k,v in columns.items()}
    n=validate_arrays(raw);counts=coverage(raw)
    repair=sum(l['phase']=='repair' for l in labels)
    success=bool(info.get('success') and terminated and not truncated and not wall and not error
                 and not any(info.get(k) for k in ('collision','out_of_bounds','altitude_violation'))
                 and info.get('distance',math.inf)<.22 and info.get('horizontal_speed',math.inf)<.08
                 and info.get('goal_hold_steps',0)>=20)
    eligible=bool(success and len(events)==2 and 4<=pulse<=MAX_PULSE_STEPS and repair>=20
                  and counts['scripted_correction_frames']>=4)
    outcome={k:_json_value(info.get(k)) for k in ('success','collision','out_of_bounds','altitude_violation','distance','horizontal_speed','goal_hold_steps')}
    outcome.update(eligible_for_training=eligible,terminated=bool(terminated),truncated=bool(truncated),
                   wall_budget_reached=wall,error=error,frames=n,scripted_pulse_steps=pulse,
                   student_steps=0,expert_repair_steps=repair,full_history_from_launch=True,**counts)
    return raw,labels,events,outcome


def check_episode(root,row,require_eligible=False):
    directory=Path(root)/row['directory']
    if row['directory']!=row['episode_id'] or Path(row['directory']).name!=row['directory']:
        raise ValueError('Unsafe wall episode directory')
    if json.loads((directory/'episode.json').read_text())!=row:raise ValueError('Wall episode record differs')
    if set(row['files'])!={'arrays.npz','labels.json','events.json'}:raise ValueError('Wall payload set differs')
    for name,value in row['files'].items():
        if file_hash(directory/name)!=value['sha256']:raise ValueError('Wall payload hash differs')
    with np.load(directory/'arrays.npz',allow_pickle=False) as archive:raw={k:archive[k] for k in archive.files}
    n=validate_arrays(raw);labels=json.loads((directory/'labels.json').read_text());events=json.loads((directory/'events.json').read_text())
    if n!=row['n'] or len(labels)!=n:raise ValueError('Wall causal row count differs')
    for i,label in enumerate(labels):
        if (label['step']!=i or abs(label['timestamp']-raw['timestamps'][i])>1e-8
            or label.get('valid') is not True or label['status'].get('valid') is not True
            or label['label_policy']!=TEACHER or label['behavior_policy']!=(SCRIPTED if raw['behavior_scripted'][i] else TEACHER)
            or label.get('phase') not in ('approach','pulse','repair')
            or (label['phase']=='pulse')!=bool(raw['behavior_scripted'][i])
            or (label['phase']!='approach')!=bool(raw['recovery'][i])
            or any(not isinstance(label.get(k),(int,float)) or not math.isfinite(label[k]) or label[k]<0
                   for k in ('actual_goal_distance_m','obstacle_clearance_m'))
            or not math.isfinite(label.get('preaction_yaw',float('nan')))
            or not np.allclose(label['requested_behavior_action'],raw['executed_actions'][i],rtol=0,atol=1e-6)):
            raise ValueError('Wall label/behavior provenance differs')
    if require_eligible and row['eligible_for_training'] is not True:raise ValueError('Wall flight not qualified')
    if row['eligible_for_training']:
        o=row['outcome'];indices=np.flatnonzero(raw['behavior_scripted']);counts=coverage(raw)
        if (not n or not len(indices) or len(events)!=2 or [e['kind'] for e in events]!=['scripted_wall_drift_begin','expert_wall_repair_begin']
            or events[0]['step']!=int(indices[0]) or events[1]['step']!=int(indices[-1]+1)
            or not 4<=len(indices)<=MAX_PULSE_STEPS or indices[0]<40 or not raw['terminal'][-1]
            or o.get('eligible_for_training') is not True or o.get('success') is not True or o.get('terminated') is not True
            or o.get('full_history_from_launch') is not True or o.get('frames')!=n or o.get('student_steps')!=0
            or o.get('scripted_pulse_steps')!=len(indices) or o.get('expert_repair_steps')!=sum(l['phase']=='repair' for l in labels)
            or o.get('expert_repair_steps',0)<20 or any(o.get(k)!=v for k,v in counts.items())
            or counts['scripted_correction_frames']<4
            or any(o.get(k) for k in ('collision','out_of_bounds','altitude_violation','truncated','error','wall_budget_reached'))
            or any(not isinstance(o.get(k),(int,float)) or not math.isfinite(o[k]) or o[k]<0 for k in ('distance','horizontal_speed','goal_hold_steps'))
            or o['distance']>=.22 or o['horizontal_speed']>=.08 or o['goal_hold_steps']<20):
            raise ValueError('Wall repair qualification differs')
        first,last=int(indices[0]),int(indices[-1]+1)
        if (any(l['phase']!='approach' for l in labels[:first]) or any(l['phase']!='repair' for l in labels[last:])
            or any(abs(e['timestamp']-raw['timestamps'][e['step']])>1e-8 for e in events)
            or not .90<=labels[first]['obstacle_clearance_m']<=1.20 or labels[first]['actual_goal_distance_m']<=3
            or any(l['obstacle_clearance_m']<=RELEASE_CLEARANCE for l in labels[first:last])):
            raise ValueError('Wall pulse boundary/guard differs')
        command=np.asarray(events[0]['world_command_xy'],dtype=float)
        if command.shape!=(2,) or not np.isfinite(command).all() or abs(np.linalg.norm(command)-PULSE_SPEED)>1e-6:
            raise ValueError('Wall world pulse magnitude differs')
        direction=np.asarray(events[0]['nearest_point_xy'])-np.asarray(events[0]['start_xy'])
        if not np.allclose(command,PULSE_SPEED*direction/np.linalg.norm(direction),rtol=0,atol=1e-6):
            raise ValueError('Wall world pulse direction differs')
        for i in indices:
            expected=normalized_velocity_action(np.r_[world_to_heading(command,labels[i]['preaction_yaw']),0.])
            if not np.allclose(raw['executed_actions'][i],expected,rtol=0,atol=1e-6):
                raise ValueError('Wall pulse execution differs from fixed world command')
        reason=events[1].get('reason')
        clearance=labels[last]['obstacle_clearance_m']
        if (reason!='clearance_guard' if clearance<=RELEASE_CLEARANCE else reason!='pulse_cap' or len(indices)!=MAX_PULSE_STEPS):
            raise ValueError('Wall pulse end reason differs')
    return n


def save_manifest(output,value):
    rows=value['episodes'];value.update(total_frames=sum(r['n'] for r in rows),qualified_flights=sum(r['eligible_for_training'] for r in rows),
       independent_layouts=len({r['layout_id'] for r in rows}),far_active_braking_frames=sum(r['outcome']['far_active_braking_frames'] for r in rows),
       far_slow_target_frames=sum(r['outcome']['far_slow_target_frames'] for r in rows))
    atomic_json(output/'manifest.json',value);atomic_json(output/'manifest.sha256.json',dict(sha256=file_hash(output/'manifest.json')))


def collect(output,split,wall_seconds=3600,max_episodes=None,resume=False):
    cases=flight_plan(split);sources=source_identity();output=Path(output).resolve()
    if not math.isfinite(wall_seconds) or not 0<wall_seconds<=7200:raise ValueError('Bounded wall collection required')
    if output.is_relative_to(Path('/Volumes')):raise ValueError('Active collection must be local')
    if resume:
        if file_hash(output/'manifest.json')!=json.loads((output/'manifest.sha256.json').read_text())['sha256']:raise ValueError('Wall manifest hash mismatch')
        value=json.loads((output/'manifest.json').read_text());rows=value['episodes']
        if value['schema']!=SCHEMA or value['registered_plan']!=cases or value['source_hashes']!=sources or value['split']!=split:raise ValueError('Wall collection identity changed')
        if len(rows)>len(cases) or len({r['episode_id'] for r in rows})!=len(rows):raise ValueError('Duplicate/excess wall cases')
        for i,row in enumerate(rows):
            if any(row.get(k)!=v for k,v in cases[i].items()):raise ValueError('Wall case registration differs')
            check_episode(output,row,True)
    else:
        output.mkdir(parents=True,exist_ok=False);(output/'source-snapshot').mkdir()
        for name in sources:shutil.copyfile(Path(__file__).with_name(name),output/'source-snapshot'/name)
        value=dict(schema=SCHEMA,contract=MODEL_CONTRACT,model_contract=MODEL_CONTRACT,split=split,source_hashes=sources,
          registered_plan=cases,episodes=[],simulator_only=True,device='cpu_physics_only',policy_inference=False,
          claim='controlled wall disturbance with state-based expert labels; not DAgger',teacher_contract=TEACHER,
          collection=dict(max_steps=MAX_STEPS,max_pulse_steps=MAX_PULSE_STEPS,pulse_speed_m_s=PULSE_SPEED,
                          release_clearance_m=RELEASE_CLEARANCE,label_timing='actual_preaction_state',student_inputs=['frames','state','maps']))
    value.update(status='collecting',eligible_for_training=False);save_manifest(output,value)
    from .recovery96_env import RecoveryEnv
    deadline=time.monotonic()+wall_seconds;start=len(value['episodes'])
    for item in cases[start:]:
        if time.monotonic()>=deadline or (max_episodes is not None and len(value['episodes'])-start>=max_episodes):break
        env=None
        try:
            env=RecoveryEnv(noise_profile='low-drift',max_steps=MAX_STEPS)
            env.reset(seed=item['seed'],family=item['family'],scenario='baseline')
            settings=_json_value(env.settings())
            if value.get('environment',settings)!=settings:raise ValueError('Wall environment changed')
            value['environment']=settings
            raw,labels,events,outcome=collect_episode(env,WallRecoveryExpert(env),deadline)
        except Exception as exc:
            raw={k:np.empty((0,*s),dtype=DTYPES[k]) for k,s in SHAPES.items()};labels=[];events=[]
            outcome=dict(success=False,collision=False,out_of_bounds=False,altitude_violation=False,distance=None,horizontal_speed=None,
             goal_hold_steps=0,eligible_for_training=False,terminated=False,truncated=False,wall_budget_reached=time.monotonic()>=deadline,
             error=f'{type(exc).__name__}: {exc}',frames=0,scripted_pulse_steps=0,student_steps=0,expert_repair_steps=0,
             full_history_from_launch=True,far_active_braking_frames=0,far_slow_target_frames=0,
             executed_repair_braking_frames=0,executed_repair_slow_frames=0,scripted_correction_frames=0,
             incomplete_buffers_unavailable=True)
        finally:
            if env is not None:env.close()
        row=_write_episode(output,item,raw,labels,events,outcome)
        try:check_episode(output,row)
        except Exception as exc:
            row['eligible_for_training']=False;row['outcome']['eligible_for_training']=False
            row['outcome']['validation_error']=f'{type(exc).__name__}: {exc}';atomic_json(output/row['directory']/'episode.json',row)
        value['episodes'].append(row);save_manifest(output,value)
        print(json.dumps(dict(episode_id=item['episode_id'],frames=row['n'],outcome=row['outcome'])),flush=True)
        if not row['eligible_for_training']:
            value.update(status='needs_review',eligible_for_training=False);save_manifest(output,value);return value
    done=len(value['episodes'])==len(cases)
    brake_frames=sum(r['outcome']['executed_repair_braking_frames'] for r in value['episodes'])
    brake_flights=sum(r['outcome']['executed_repair_braking_frames']>0 for r in value['episodes'])
    slow_frames=sum(r['outcome']['executed_repair_slow_frames'] for r in value['episodes'])
    corpus_qualified=brake_frames>=20 and brake_flights>=5 and slow_frames>=100
    value.update(status=('complete' if corpus_qualified else 'needs_review') if done else 'bounded_partial',
        eligible_for_training=done and corpus_qualified and all(r['eligible_for_training'] for r in value['episodes']),
        executed_repair_braking_frames=brake_frames,executed_repair_braking_flights=brake_flights,
        executed_repair_slow_frames=slow_frames,
        corpus_qualification=dict(minimum_braking_frames=20,minimum_braking_flights=5,
            minimum_slow_repair_frames=100,minimum_scripted_correction_frames_per_flight=4))
    save_manifest(output,value);return value


def main():
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);p.add_argument('--split',choices=['train','validation'],required=True)
    p.add_argument('--wall-seconds',type=float,default=3600);p.add_argument('--max-episodes',type=int);p.add_argument('--resume',action='store_true')
    a=p.parse_args();result=collect(a.output,a.split,a.wall_seconds,a.max_episodes,a.resume)
    print(json.dumps({k:result[k] for k in ('status','qualified_flights','total_frames','far_active_braking_frames','far_slow_target_frames')}),flush=True)


if __name__=='__main__':main()
