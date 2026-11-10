"""CPU-only full-route premature-stop repair demonstrations.

The behavior follows the expert from the original launch, briefly commands
zero velocity outside the goal, then resumes the expert to a qualified hold.
Every target labels the actual pre-action observation, including the scripted
pause. This is controlled disturbance collection, not learned-policy DAgger.
Old datasets and the recovery-v2 observation/action contract remain unchanged.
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
from .recovery96_collection import (
    MODEL_CONTRACT, SHAPES as BASE_SHAPES, DTYPES as BASE_DTYPES,
    SOURCE_FILES as BASE_SOURCES, _write_episode,
    validate_episode_arrays as validate_base_arrays,
)

SCHEMA = 'recovery96-fullhistory-scripted-stop-repair-v1'
SCENARIO = 'full-route-premature-stop-repair'
SOURCE_FILES = tuple(sorted(set(BASE_SOURCES + ('recovery96_stoprepair.py',))))
SHAPES = {**BASE_SHAPES, 'behavior_scripted': ()}
DTYPES = {**BASE_DTYPES, 'behavior_scripted': np.bool_}
MAX_STEPS = 1600
MIN_PAUSE_STEPS = 60
MAX_PAUSE_STEPS = 100
MIN_SLOW_STEPS = 20
SLOW_SPEED_M_S = .05
TEACHER = 'recovery_velocity_geometry_expert'
SCRIPTED = 'registered_zero_velocity_pause'


def flight_plan(split):
    if split not in ('train', 'validation'):
        raise ValueError('Stop repair only permits fresh train/validation layouts')
    start = {'train': 1900000, 'validation': 1910000}[split]
    return [dict(episode_id=f'{split}-{i:02d}-stop-repair', seed=start+i,
                 family=family, layout_id=f'{start+i}:{family}', scenario=SCENARIO,
                 stop_trigger_distance_m=(.45, .60, .80, 1.00)[i % 4])
            for i, family in enumerate(DIVERSE_FAMILIES)]


def source_identity():
    return {name: file_hash(Path(__file__).with_name(name)) for name in SOURCE_FILES}


def slow_finish_mask(raw):
    distance = np.linalg.norm(raw['state'][:, :2], axis=1)
    speed = np.linalg.norm(raw['state'][:, 3:5], axis=1)
    return (distance >= .22) & (distance <= 1.2) & (speed < SLOW_SPEED_M_S)


def validate_arrays(raw):
    if set(raw) != set(SHAPES):
        raise ValueError('Stop-repair array keys differ')
    n = validate_base_arrays({k: raw[k] for k in BASE_SHAPES})
    scripted = raw['behavior_scripted']
    if scripted.shape != (n,) or scripted.dtype != np.bool_ or raw['behavior_student'].any():
        raise ValueError('Scripted behavior must never be called student behavior')
    if n > MAX_STEPS:
        raise ValueError('Flight budget exceeded')
    selected = np.flatnonzero(scripted)
    if len(selected) and (len(selected) > MAX_PAUSE_STEPS or np.any(np.diff(selected) != 1)):
        raise ValueError('Expected one bounded, contiguous scripted pause')
    if not np.allclose(raw['executed_actions'][scripted], 0., rtol=0, atol=1e-7):
        raise ValueError('Registered pause must command zero horizontal velocity/yaw')
    if not np.allclose(raw['actions'][~scripted], raw['executed_actions'][~scripted], rtol=0, atol=1e-6):
        raise ValueError('Expert execution/target mismatch outside scripted pause')
    return n


def collect_episode(env, expert, item, deadline, clock=time.monotonic):
    columns = {k: [] for k in SHAPES}
    labels, events = [], []
    obs = env._observation()
    phase = 'approach'
    paused_steps = slow_steps = 0
    terminated = truncated = wall = False
    error = None
    info = {}
    for step in range(MAX_STEPS):
        if clock() >= deadline:
            wall = True
            break
        inputs = _inputs(obs)
        timestamp = float(obs['timestamp'])
        actual_distance = float(np.linalg.norm(env.goal[:2]-env.raw[:2]))
        actual_speed = float(np.linalg.norm(env.raw[10:12]))
        clearance = float(env.teacher_clearance())
        try:
            target, status = expert.action()
            target = np.asarray(target, dtype=np.float32)
            if (status.get('valid') is not True or target.shape != (3,)
                    or not np.isfinite(target).all() or np.any(np.abs(target) > 1.000001)):
                raise ValueError('Invalid current-state expert action')
        except ValueError as exc:
            error = f'invalid_teacher: {exc}'
            break
        if phase == 'approach' and actual_distance <= item['stop_trigger_distance_m']:
            if step < 200 or actual_distance <= .22 or clearance <= .7:
                error = 'unqualified_full_route_pause_origin'
                break
            phase = 'pause'
            events.append(dict(kind='scripted_pause_begin', step=step, timestamp=timestamp,
                               actual_distance_m=actual_distance, clearance_m=clearance))
        if phase == 'pause':
            slow_steps = slow_steps+1 if actual_speed < SLOW_SPEED_M_S and .22 < actual_distance <= 1.2 else 0
            if paused_steps >= MIN_PAUSE_STEPS and slow_steps >= MIN_SLOW_STEPS:
                phase = 'repair'
                events.append(dict(kind='expert_repair_begin', step=step, timestamp=timestamp,
                                   actual_distance_m=actual_distance, actual_speed_m_s=actual_speed))
            elif paused_steps >= MAX_PAUSE_STEPS:
                error = 'pause_failed_to_create_stationary_outside_goal_state'
                break
        scripted = phase == 'pause'
        requested = np.zeros(3, np.float32) if scripted else target
        following, _, terminated, truncated, info = env.step(requested)
        executed = np.asarray(info['applied_action'], dtype=np.float32)
        observed_distance = float(np.linalg.norm(inputs['state'][:2]))
        values = {**inputs, 'actions': target.copy(), 'executed_actions': executed.copy(),
                  'behavior_student': False, 'behavior_scripted': scripted,
                  'timestamps': timestamp, 'next_timestamps': float(following['timestamp']),
                  'terminal': bool(terminated or truncated), 'teacher_valid': True,
                  'critical': bool(clearance <= 1. or observed_distance <= 1.5),
                  'recovery': phase != 'approach', 'goal_capture': observed_distance <= 1.5}
        for key in columns:
            columns[key].append(values[key])
        labels.append(dict(step=step, timestamp=timestamp, valid=True,
                           status=_json_value(status), transition_executed=True,
                           label_policy=TEACHER, behavior_policy=SCRIPTED if scripted else TEACHER,
                           phase=phase, requested_behavior_action=requested.tolist(),
                           actual_goal_distance_m=actual_distance, actual_speed_m_s=actual_speed,
                           teacher_clearance_m=clearance, privileged_diagnostics_only=True))
        paused_steps += int(scripted)
        obs = following
        if terminated or truncated:
            break
    raw = {k: np.asarray(v, dtype=DTYPES[k]).reshape((-1, *SHAPES[k])) for k, v in columns.items()}
    n = validate_arrays(raw)
    slow = slow_finish_mask(raw)
    corrective_slow = slow & (np.linalg.norm(raw['actions'][:, :2], axis=1) > .05)
    slow_count = int(corrective_slow.sum())
    resumed_count = sum(l['phase'] == 'repair' for l in labels)
    success = bool(info.get('success') and terminated and not truncated and not wall and not error
                   and not any(info.get(k) for k in ('collision','out_of_bounds','altitude_violation'))
                   and info.get('distance', math.inf) < .22 and info.get('horizontal_speed', math.inf) < .08
                   and info.get('goal_hold_steps', 0) >= 20)
    eligible = bool(success and len(events) == 2 and MIN_PAUSE_STEPS <= paused_steps <= MAX_PAUSE_STEPS
                    and slow_count >= MIN_SLOW_STEPS and resumed_count >= 20)
    outcome = {k: _json_value(info.get(k)) for k in ('success','collision','out_of_bounds',
                'altitude_violation','distance','horizontal_speed','goal_hold_steps')}
    outcome.update(eligible_for_training=eligible, terminated=bool(terminated), truncated=bool(truncated),
                   wall_budget_reached=wall, error=error, frames=n, scripted_pause_steps=paused_steps,
                   student_steps=0, slow_finish_corrective_frames=slow_count,
                   expert_repair_steps=resumed_count, full_history_from_launch=True)
    return raw, labels, events, outcome


def check_episode(root, row, require_eligible=False):
    directory = Path(root)/row['directory']
    if row['directory'] != row['episode_id'] or Path(row['directory']).name != row['directory']:
        raise ValueError('Invalid episode directory')
    if json.loads((directory/'episode.json').read_text()) != row:
        raise ValueError('Episode record differs')
    if set(row['files']) != {'arrays.npz','labels.json','events.json'}:
        raise ValueError('Episode payload file set differs')
    for name, entry in row['files'].items():
        if name not in ('arrays.npz','labels.json','events.json') or file_hash(directory/name) != entry['sha256']:
            raise ValueError('Episode payload hash differs')
    with np.load(directory/'arrays.npz', allow_pickle=False) as archive:
        raw = {k: archive[k] for k in archive.files}
    n = validate_arrays(raw)
    labels = json.loads((directory/'labels.json').read_text())
    events = json.loads((directory/'events.json').read_text())
    if len(labels) != n or row['n'] != n:
        raise ValueError('Causal label/array length mismatch')
    for i, label in enumerate(labels):
        if (label['step'] != i or abs(label['timestamp']-raw['timestamps'][i]) > 1e-8
                or label.get('valid') is not True or label['status'].get('valid') is not True
                or label['label_policy'] != TEACHER or label['behavior_policy'] != (SCRIPTED if raw['behavior_scripted'][i] else TEACHER)
                or label.get('phase') not in ('approach','pause','repair')
                or (label['phase']=='pause') != bool(raw['behavior_scripted'][i])
                or any(not isinstance(label.get(k),(int,float)) or not math.isfinite(label[k]) or label[k]<0
                       for k in ('actual_goal_distance_m','actual_speed_m_s','teacher_clearance_m'))
                or not np.allclose(label['requested_behavior_action'],raw['executed_actions'][i],rtol=0,atol=1e-6)):
            raise ValueError('Causal teacher/behavior provenance mismatch')
    if require_eligible and row['eligible_for_training'] is not True:
        raise ValueError('Unqualified repair flight')
    if row['eligible_for_training']:
        selected = np.flatnonzero(raw['behavior_scripted'])
        outcome=row['outcome']
        slow_count=int((slow_finish_mask(raw)&(np.linalg.norm(raw['actions'][:,:2],axis=1)>.05)).sum())
        resumed_count=sum(label['phase']=='repair' for label in labels)
        if (not n or not len(selected) or len(events) != 2 or [e['kind'] for e in events] != ['scripted_pause_begin','expert_repair_begin']
                or events[0]['step'] != int(selected[0]) or events[1]['step'] != int(selected[-1]+1)
                or len(selected) < MIN_PAUSE_STEPS or events[0]['step'] < 200
                or not raw['terminal'][-1] or not row['outcome']['success']
                or not row['outcome']['full_history_from_launch']
                or row['outcome']['goal_hold_steps'] < 20 or row['outcome']['distance'] >= .22
                or row['outcome']['horizontal_speed'] >= .08
                or any(row['outcome'].get(k) for k in ('collision','out_of_bounds','altitude_violation','truncated','error','wall_budget_reached'))
                or any(not isinstance(outcome.get(k),(int,float)) or not math.isfinite(outcome[k]) or outcome[k]<0
                       for k in ('distance','horizontal_speed','goal_hold_steps'))
                or outcome.get('eligible_for_training') is not True or outcome.get('terminated') is not True
                or outcome.get('frames')!=n or outcome.get('student_steps')!=0
                or outcome.get('scripted_pause_steps')!=len(selected)
                or outcome.get('slow_finish_corrective_frames')!=slow_count
                or outcome.get('expert_repair_steps')!=resumed_count or resumed_count<20
                or slow_count < MIN_SLOW_STEPS):
            raise ValueError('Successful repair qualification differs')
        first,last=int(selected[0]),int(selected[-1]+1)
        if (any(l['phase']!='approach' for l in labels[:first])
                or any(l['phase']!='repair' for l in labels[last:])
                or any(abs(event['timestamp']-raw['timestamps'][event['step']])>1e-8 for event in events)
                or not .22<labels[first]['actual_goal_distance_m']<=row['stop_trigger_distance_m']
                or labels[first]['teacher_clearance_m']<=.7
                or not .22<labels[last]['actual_goal_distance_m']<=1.2
                or labels[last]['actual_speed_m_s']>=SLOW_SPEED_M_S):
            raise ValueError('Pause/recovery phase registration differs')
    return n


def write_manifest(output, manifest):
    rows = manifest['episodes']
    manifest['total_frames'] = sum(r['n'] for r in rows)
    manifest['qualified_flights'] = sum(r['eligible_for_training'] for r in rows)
    manifest['slow_finish_corrective_frames'] = sum(r['outcome']['slow_finish_corrective_frames'] for r in rows)
    manifest['independent_layouts'] = len({r['layout_id'] for r in rows})
    atomic_json(output/'manifest.json',manifest)
    atomic_json(output/'manifest.sha256.json',dict(sha256=file_hash(output/'manifest.json')))


def collect(output, split, wall_seconds=3600, max_episodes=None, resume=False):
    cases = flight_plan(split)
    if not math.isfinite(wall_seconds) or not 0 < wall_seconds <= 7200:
        raise ValueError('Collection requires a wall bound <=7200 seconds')
    if max_episodes is not None and (type(max_episodes) is not int or max_episodes < 1):
        raise ValueError('Invalid episode limit')
    output = Path(output).resolve()
    if output.is_relative_to(Path('/Volumes')):
        raise ValueError('Collect locally, mirror only after mount and hash checks')
    sources = source_identity()
    if resume:
        if file_hash(output/'manifest.json') != json.loads((output/'manifest.sha256.json').read_text())['sha256']:
            raise ValueError('Manifest hash mismatch')
        manifest = json.loads((output/'manifest.json').read_text())
        if (manifest['schema'] != SCHEMA or manifest['source_hashes'] != sources
                or manifest['registered_plan'] != cases or manifest['split'] != split):
            raise ValueError('Cannot resume changed collection identity')
        rows=manifest['episodes']
        if (len(rows)>len(cases) or len({r['episode_id'] for r in rows})!=len(rows)
                or len({r['layout_id'] for r in rows})!=len(rows)):
            raise ValueError('Repeated or excess registered episode')
        for index,row in enumerate(rows):
            if any(row.get(k)!=v for k,v in cases[index].items()):
                raise ValueError('Episode identity/order differs from registration')
            check_episode(output,row)
        if manifest['episodes'] and not manifest['episodes'][-1]['eligible_for_training']:
            raise ValueError('Preserve failed attempt; review before creating a new version')
    else:
        output.mkdir(parents=True,exist_ok=False)
        (output/'source-snapshot').mkdir()
        for name in sources:
            shutil.copyfile(Path(__file__).with_name(name),output/'source-snapshot'/name)
        manifest=dict(schema=SCHEMA,contract=MODEL_CONTRACT,model_contract=MODEL_CONTRACT,
                      split=split,registered_plan=cases,source_hashes=sources,episodes=[],
                      simulator_only=True,device='cpu_physics_only',policy_inference=False,
                      behavior='expert prefix; scripted zero-velocity pause; expert repair',
                      claim='controlled full-history disturbance demonstrations; not DAgger',
                      protected_namespaces=[[1740000,1900000]],
                      collection=dict(max_steps=MAX_STEPS,pause_steps_min=MIN_PAUSE_STEPS,
                                      pause_steps_max=MAX_PAUSE_STEPS,minimum_corrective_slow_frames=MIN_SLOW_STEPS,
                                      label_timing='actual pre-action RGB/state/map',student_inputs=['frames','state','maps']))
    manifest.update(status='collecting',eligible_for_training=False)
    write_manifest(output,manifest)
    from .recovery96_env import RecoveryEnv, RecoveryExpert
    deadline = time.monotonic()+wall_seconds
    started = len(manifest['episodes'])
    for item in cases[started:]:
        if time.monotonic() >= deadline or (max_episodes is not None and len(manifest['episodes'])-started >= max_episodes):
            break
        env = None
        try:
            env = RecoveryEnv(noise_profile='low-drift',max_steps=MAX_STEPS)
            env.reset(seed=item['seed'],family=item['family'],scenario='baseline')
            settings = _json_value(env.settings())
            if manifest.get('environment',settings) != settings:
                raise ValueError('Environment changed within registration')
            manifest['environment'] = settings
            raw,labels,events,outcome = collect_episode(env,RecoveryExpert(env),item,deadline)
        except Exception as exc:
            # Keep the failed registered attempt; never search for an easier seed.
            # Unexpected exceptions may prevent recovering in-memory frames,
            # which is stated explicitly rather than fabricating a complete flight.
            raw={k:np.empty((0,*shape),dtype=DTYPES[k]) for k,shape in SHAPES.items()}
            labels=[];events=[]
            outcome=dict(success=False,collision=False,out_of_bounds=False,altitude_violation=False,
                         distance=None,horizontal_speed=None,goal_hold_steps=0,eligible_for_training=False,
                         terminated=False,truncated=False,wall_budget_reached=time.monotonic()>=deadline,
                         error=f'{type(exc).__name__}: {exc}',frames=0,scripted_pause_steps=0,student_steps=0,
                         slow_finish_corrective_frames=0,expert_repair_steps=0,full_history_from_launch=True,
                         incomplete_buffers_unavailable=True)
        finally:
            if env is not None: env.close()
        row = _write_episode(output,item,raw,labels,events,outcome)
        try:
            check_episode(output,row)
        except Exception as exc:
            row['eligible_for_training']=False
            row['outcome']['eligible_for_training']=False
            row['outcome']['validation_error']=f'{type(exc).__name__}: {exc}'
            atomic_json(output/row['directory']/'episode.json',row)
        manifest['episodes'].append(row)
        write_manifest(output,manifest)
        print(json.dumps(dict(episode_id=item['episode_id'],frames=row['n'],outcome=outcome)),flush=True)
        if not row['eligible_for_training']:
            manifest.update(status='needs_review',eligible_for_training=False)
            write_manifest(output,manifest)
            return manifest
    complete = len(manifest['episodes']) == len(cases)
    manifest.update(status='complete' if complete else 'bounded_partial',
                    eligible_for_training=complete and all(r['eligible_for_training'] for r in manifest['episodes']))
    write_manifest(output,manifest)
    return manifest


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--split',choices=['train','validation'],required=True)
    p.add_argument('--wall-seconds',type=float,default=3600)
    p.add_argument('--max-episodes',type=int)
    p.add_argument('--resume',action='store_true')
    args=p.parse_args()
    value=collect(args.output,args.split,args.wall_seconds,args.max_episodes,args.resume)
    print(json.dumps({k:value[k] for k in ['status','qualified_flights','total_frames','slow_finish_corrective_frames']}),flush=True)


if __name__=='__main__':
    main()
