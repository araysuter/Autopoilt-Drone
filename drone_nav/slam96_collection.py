"""Source-bound, resumable CPU expert collection for the causal 96-cell map.

Every registered flight is retained, including teacher failures. Resuming a wall
interruption retains that attempt and restarts the same deterministic flight;
completed unsafe flights are never silently retried or removed. No learner runs.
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
from .velocity_collection import SOURCE_FILES as BASE_SOURCES, _json_value

MODEL_CONTRACT = 'slam224-map3x96-gru512-localstate13-bodyxyyaw20hz-v1'
SCHEMA = 'slam96-independent-layout-expert-v1'
REGISTRATION = SCHEMA
TRAIN_SEEDS = tuple(range(1740000, 1740032))
VALIDATION_SEEDS = tuple(range(1750000, 1750008))
DEVELOPMENT_SEEDS = tuple(range(1760000, 1760008))
FINAL_RESERVED_NAMESPACE = (1770000, 1780000)
MIN_TRAIN_FRAMES = 10000
SOURCE_FILES = tuple(sorted(set(BASE_SOURCES + (
    'attitude_collection.py', 'velocity_collection.py', 'slam96_collection.py',
    'slam96_model.py', 'slam96_observation.py', 'slam96_env.py',
    'slam_env.py', 'slam_observation.py', 'slam_model.py', 'velocity_model.py'))))
SHAPES = dict(frames=(224,224,3), state=(13,), maps=(3,96,96), actions=(3,),
              timestamps=(), next_timestamps=(), terminal=(), teacher_valid=())
DTYPES = dict(frames=np.uint8, maps=np.uint8, state=np.float32,
              actions=np.float32, timestamps=np.float64, next_timestamps=np.float64,
              terminal=np.bool_, teacher_valid=np.bool_)


def flight_plan(split):
    """Freeze independent layouts, pairing only disturbance variants per layout."""
    if split not in ('train','validation','development','final'):
        raise ValueError('Unregistered split')
    start = dict(train=1740000, validation=1750000, development=1760000, final=1770000)[split]
    count = 32 if split == 'train' else 8
    return [dict(episode_id=f'{split}-{i:02d}-{disturbance}', seed=start+i,
                 family=DIVERSE_FAMILIES[i % 8], layout_id=f'{start+i}:{DIVERSE_FAMILIES[i % 8]}',
                 disturbance=disturbance)
            for i in range(count) for disturbance in ('baseline','lateral-velocity','heading-overshoot')]


plan = flight_plan


def source_identity():
    return {name:file_hash(Path(__file__).with_name(name)) for name in SOURCE_FILES}


def _save_manifest(output, value):
    value['total_frames'] = sum(row['n'] for row in value['episodes'])
    value['action_profile'] = {key:sum(row['action_profile'][key] for row in value['episodes'])
                               for key in action_profile(np.empty((0,3)))}
    value['independent_layouts'] = len({row['layout_id'] for row in value['episodes']})
    atomic_json(output/'manifest.json', value)
    atomic_json(output/'manifest.sha256.json', {'sha256':file_hash(output/'manifest.json')})


def _inputs(obs):
    result = {}
    for key, name in [('frames','frame'), ('state','state'), ('maps','map')]:
        array = np.asarray(obs[name])
        if array.shape != SHAPES[key] or not np.isfinite(array).all():
            raise ValueError(f'Invalid observation {name}')
        if key == 'frames' and array.dtype != np.uint8:
            raise ValueError('RGB must be uint8')
        if key == 'maps' and not np.isin(array, (0,1)).all():
            raise ValueError('Lossless uint8 map requires binary channels')
        result[key] = array.astype(DTYPES[key], copy=True)
    return result


def _episode(env, expert, *, disturbance, deadline, max_steps=1200,
             clock=time.monotonic, perturb=None):
    if perturb is None:
        from .velocity_control import perturb_velocity_env, EVALUATION_DISTURBANCE_CONTRACT
        def perturb(env, kind):
            return perturb_velocity_env(env, kind, semantics=EVALUATION_DISTURBANCE_CONTRACT)
    columns = {key:[] for key in SHAPES}
    labels, events = [], []
    obs = env._observation()
    applied = disturbance == 'baseline'
    terminated = truncated = wall_reached = False
    info, error = {}, None
    for index in range(max_steps):
        if clock() >= deadline:
            wall_reached = True
            break
        if not applied and index == 40:
            try:
                obs = perturb(env, disturbance)
                applied = True
                events.append(dict(step=index, timestamp=float(obs['timestamp']),
                                   kind=disturbance, applied=True))
            except ValueError as exc:
                error = f'unsafe_disturbance_origin: {exc}'
                events.append(dict(step=index, timestamp=float(obs['timestamp']),
                                   kind=disturbance, applied=False, error=str(exc)))
                break
        # Copy current inputs before stepping: simulator buffers may be mutable.
        values = _inputs(obs)
        timestamp = float(obs['timestamp'])
        try:
            target, status = expert.action()
            target = np.asarray(target, dtype=np.float32)
            valid = (status.get('valid') is True and target.shape == (3,)
                     and np.isfinite(target).all() and np.all(np.abs(target) <= 1.000001))
        except ValueError as exc:
            target, status, valid = np.zeros(3,np.float32), dict(valid=False, reason=str(exc)), False
        label = dict(step=index, timestamp=timestamp, valid=bool(valid),
                     status=_json_value(status), transition_executed=bool(valid),
                     behavior_policy='velocity_geometry_expert', label_policy='velocity_geometry_expert')
        labels.append(label)
        if not valid:
            error = 'invalid_expert_origin'
            label['raw_action'] = _json_value(target)
            break
        # Target comes from actual current simulator state, before this transition.
        following, _, terminated, truncated, info = env.step(target)
        values.update(actions=target.copy(), timestamps=timestamp,
                      next_timestamps=float(following['timestamp']),
                      terminal=bool(terminated or truncated), teacher_valid=True)
        for key in columns: columns[key].append(values[key])
        obs = following
        if terminated or truncated: break
    arrays = {key:np.asarray(values,dtype=DTYPES[key]).reshape((-1,*SHAPES[key]))
              for key,values in columns.items()}
    outcome = {key:_json_value(info.get(key)) for key in
               ('success','collision','out_of_bounds','altitude_violation','distance')}
    eligible = bool(len(arrays['actions']) and info.get('success') and terminated and not truncated
                    and not any(info.get(k) for k in ('collision','out_of_bounds','altitude_violation'))
                    and applied and error is None and not wall_reached)
    outcome.update(terminated=bool(terminated), truncated=bool(truncated), error=error,
                   wall_budget_reached=wall_reached, disturbance_applied=applied,
                   eligible_for_training=eligible)
    return arrays, labels, events, outcome


def action_profile(actions):
    actions=np.asarray(actions)
    return dict(count=len(actions), forward_gt_point8=int(np.sum(actions[:,0]>.8)),
                abs_yaw_lt_point05=int(np.sum(np.abs(actions[:,2])<.05)),
                abs_yaw_ge_point2=int(np.sum(np.abs(actions[:,2])>=.2)),
                abs_lateral_ge_point2=int(np.sum(np.abs(actions[:,1])>=.2)))


def _write_episode(output, item, arrays, labels, events, outcome):
    directory = output/item['episode_id']
    directory.mkdir()
    temp = directory/'arrays.tmp.npz'
    np.savez_compressed(temp, **arrays)
    os.replace(temp, directory/'arrays.npz')
    atomic_json(directory/'labels.json', labels)
    atomic_json(directory/'disturbances.json', events)
    row = {**item, 'directory':item['episode_id'], 'n':len(arrays['actions']),
           'outcome':outcome, 'eligible_for_training':outcome['eligible_for_training'],
           'action_profile':action_profile(arrays['actions']),
           'files':{name:{'sha256':file_hash(directory/name)} for name in
                    ('arrays.npz','labels.json','disturbances.json')}}
    atomic_json(directory/'episode.json', row)
    return row


def validate_episode_arrays(raw):
    """Validate one complete ordered trajectory, before any sequence slicing."""
    if set(raw) != set(SHAPES): raise ValueError('Array keys differ')
    n = len(raw['actions'])
    for key,shape in SHAPES.items():
        array=np.asarray(raw[key])
        if array.shape != (n,*shape) or array.dtype != DTYPES[key] or not np.isfinite(array).all():
            raise ValueError(f'Invalid array {key}')
    if not np.isin(raw['maps'],(0,1)).all(): raise ValueError('Map values differ')
    if np.any(raw['maps'][:,0] & raw['maps'][:,1]): raise ValueError('Occupied/free map conflict')
    if n and (not raw['teacher_valid'].all() or raw['terminal'][:-1].any()
              or np.max(np.abs(raw['actions'])) > 1.000001
              or not np.allclose(raw['timestamps'],np.arange(n)*.05,rtol=0,atol=1e-8)
              or not np.allclose(raw['next_timestamps'],raw['timestamps']+.05,rtol=0,atol=1e-8)):
        raise ValueError('Action/time/terminal contract differs')
    return n


def _check_episode(root, row, *, require_eligible):
    if row.get('directory') != row['episode_id'] or Path(row['episode_id']).name != row['episode_id']:
        raise ValueError('Unsafe episode directory')
    directory = root/row['directory']
    if json.loads((directory/'episode.json').read_text()) != row:
        raise ValueError('Episode record differs')
    for name in ('arrays.npz','labels.json','disturbances.json'):
        if file_hash(directory/name) != row['files'][name]['sha256']:
            raise ValueError('Episode file hash differs')
    with np.load(directory/'arrays.npz',allow_pickle=False) as archive:
        if set(archive.files) != set(SHAPES): raise ValueError('Array keys differ')
        n = row['n']
        if len(archive['actions']) != n: raise ValueError('Episode frame count differs')
        validate_episode_arrays({key:archive[key] for key in archive.files})
        if row.get('action_profile')!=action_profile(archive['actions']): raise ValueError('Action profile differs')
        labels=json.loads((directory/'labels.json').read_text())
        executed=[r for r in labels if r.get('transition_executed')]
        if len(executed) != n or any(r.get('step') != i or r.get('valid') is not True
                or r.get('status',{}).get('valid') is not True
                or r.get('behavior_policy') != 'velocity_geometry_expert'
                or r.get('label_policy') != 'velocity_geometry_expert'
                or abs(float(r['timestamp'])-float(archive['timestamps'][i]))>1e-8
                for i,r in enumerate(executed)):
            raise ValueError('Causal teacher qualification differs')
        eligible=row.get('eligible_for_training') is True
        if require_eligible and not eligible: raise ValueError('Ineligible episode')
        if eligible:
            outcome=row['outcome']
            if (not n or len(labels)!=n or outcome.get('success') is not True
                or outcome.get('terminated') is not True or not archive['terminal'][-1]
                or outcome.get('eligible_for_training') is not True
                or outcome.get('disturbance_applied') is not True
                or any(outcome.get(k) for k in ('collision','out_of_bounds','altitude_violation',
                    'truncated','error','wall_budget_reached'))):
                raise ValueError('Successful terminal qualification differs')
            events=json.loads((directory/'disturbances.json').read_text())
            if row['disturbance']=='baseline':
                if events: raise ValueError('Baseline disturbance differs')
            elif len(events)!=1 or events[0] != dict(step=40,timestamp=2.,kind=row['disturbance'],applied=True):
                # Timestamp integration may accumulate floating point roundoff.
                if (len(events)!=1 or events[0].get('step')!=40 or events[0].get('applied') is not True
                    or events[0].get('kind')!=row['disturbance'] or abs(events[0].get('timestamp',-1)-2.)>1e-8):
                    raise ValueError('Required disturbance event differs')


def validate_manifest(path, *, require_complete=True, expected_source_hashes=None, split=None):
    path=Path(path)
    if path.is_dir(): path/='manifest.json'
    root=path.parent
    if file_hash(path)!=json.loads((root/'manifest.sha256.json').read_text())['sha256']:
        raise ValueError('Manifest hash differs')
    value=json.loads(path.read_text())
    if value.get('schema')!=SCHEMA or value.get('contract')!=MODEL_CONTRACT or value.get('split') not in ('train','validation'):
        raise ValueError('Dataset contract/split differs')
    if split is not None and value['split']!=split: raise ValueError('Requested split differs')
    expected=flight_plan(value['split'])
    if value.get('registered_plan')!=expected: raise ValueError('Registered plan differs')
    if set(value['source_hashes'])!=set(SOURCE_FILES): raise ValueError('Source set differs')
    if expected_source_hashes is not None and value['source_hashes']!=expected_source_hashes:
        raise ValueError('Pinned source identity differs')
    for name,sha in value['source_hashes'].items():
        if file_hash(root/'source-snapshot'/name)!=sha: raise ValueError('Source snapshot differs')
    rows=value['episodes']
    for i,row in enumerate(rows):
        if i>=len(expected) or any(row.get(k)!=v for k,v in expected[i].items()):
            raise ValueError('Episode identity/order differs')
        _check_episode(root,row,require_eligible=require_complete)
    for attempt in value.get('interrupted_attempts',[]):
        if not attempt['record']['outcome'].get('wall_budget_reached'):
            raise ValueError('Only wall interruptions may be restarted')
        attempt_path=Path(attempt['path'])
        if attempt_path.is_absolute() or '..' in attempt_path.parts: raise ValueError('Unsafe attempt path')
        _check_episode(root/attempt_path.parent,attempt['record'],require_eligible=False)
    profile={key:sum(row['action_profile'][key] for row in rows) for key in action_profile(np.empty((0,3)))}
    if value.get('action_profile')!=profile: raise ValueError('Aggregate action profile differs')
    total=sum(row['n'] for row in rows)
    if value.get('total_frames')!=total or value.get('independent_layouts')!=len({r['layout_id'] for r in rows}):
        raise ValueError('Dataset totals differ')
    if require_complete and (value.get('status')!='complete' or value.get('eligible_for_training') is not True
            or len(rows)!=len(expected) or (value['split']=='train' and total<MIN_TRAIN_FRAMES)):
        raise ValueError('Dataset incomplete/failed or below fresh-frame minimum')
    return value


def collect(output, split='train', wall_seconds=1800., *, resume=False,
            env_factory=None, expert_factory=None, clock=time.monotonic, max_episodes=None):
    if split not in ('train','validation'): raise ValueError('Collection only permits train/validation')
    if not math.isfinite(wall_seconds) or not 0<wall_seconds<=3600:
        raise ValueError('Wall bound must be positive and <=3600 seconds')
    if max_episodes is not None and (type(max_episodes) is not int or max_episodes<1):
        raise ValueError('max_episodes must be a positive integer')
    output=Path(output).resolve()
    if output.is_relative_to(Path('/Volumes')):
        raise ValueError('Collect locally; verify NAS mount separately before mirroring')
    deadline=clock()+wall_seconds
    if resume:
        value=validate_manifest(output,require_complete=False,expected_source_hashes=source_identity())
        if value['split']!=split: raise ValueError('Resume split differs')
        if value['status']=='complete': return value
        if value['episodes'] and value['episodes'][-1]['outcome'].get('wall_budget_reached'):
            row=value['episodes'].pop()
            attempt=Path('interrupted-attempts')/str(len(value['interrupted_attempts']))/row['episode_id']
            (output/attempt).parent.mkdir(parents=True)
            shutil.move(str(output/row['directory']),str(output/attempt))
            value['interrupted_attempts'].append(dict(path=str(attempt),record=row))
    else:
        output.mkdir(parents=True,exist_ok=False)
        (output/'source-snapshot').mkdir()
        sources=source_identity()
        for name in sources: shutil.copyfile(Path(__file__).with_name(name),output/'source-snapshot'/name)
        value=dict(schema=SCHEMA,contract=MODEL_CONTRACT,split=split,registered_plan=flight_plan(split),
                   source_hashes=sources,simulator_only=True,status='collecting',eligible_for_training=False,
                   episodes=[],interrupted_attempts=[],
                   collection=dict(device='cpu',student_inputs=['frame','state','map'],
                       label_timing='preaction_actual_state',map_timing='current_and_past_measurements_only',
                       map_storage='lossless_binary_uint8',max_steps=1200,
                       disturbance_semantics='physical-contact-no-route-guard-v2',
                       minimum_train_frames=MIN_TRAIN_FRAMES,development_namespace=[1760000,1770000],
                       final_reserved_namespace=list(FINAL_RESERVED_NAMESPACE)))
    value.update(status='collecting',eligible_for_training=False)
    value.pop('error',None)
    _save_manifest(output,value)
    if env_factory is None:
        from .slam96_env import SlamEnv
        env_factory=SlamEnv
    if expert_factory is None:
        from .velocity_control import VelocityExpert
        expert_factory=VelocityExpert
    collected=0
    try:
        for item in flight_plan(split)[len(value['episodes']):]:
            if max_episodes is not None and collected>=max_episodes: break
            if clock()>=deadline: break
            env=env_factory(max_steps=1200)
            try:
                env.reset(seed=item['seed'],family=item['family'])
                settings=_json_value(env.settings())
                if value.get('environment',settings)!=settings: raise ValueError('Environment settings changed')
                value['environment']=settings
                arrays,labels,events,outcome=_episode(env,expert_factory(env),
                    disturbance=item['disturbance'],deadline=deadline,clock=clock)
            finally: env.close()
            row=_write_episode(output,item,arrays,labels,events,outcome)
            value['episodes'].append(row)
            collected+=1
            _save_manifest(output,value)
            print(json.dumps({k:row[k] for k in ('episode_id','n','eligible_for_training')}),flush=True)
            if outcome['wall_budget_reached']: break
        full=len(value['episodes'])==len(flight_plan(split))
        qualified=full and all(r['eligible_for_training'] for r in value['episodes'])
        qualified=qualified and (split!='train' or sum(r['n'] for r in value['episodes'])>=MIN_TRAIN_FRAMES)
        value.update(status='complete' if qualified else 'failed' if full else 'incomplete',
                     eligible_for_training=bool(qualified))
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
    parser.add_argument('--wall-seconds',type=float,default=1800.)
    parser.add_argument('--resume',action='store_true')
    parser.add_argument('--max-episodes',type=int)
    args=parser.parse_args()
    value=collect(args.output,args.split,args.wall_seconds,resume=args.resume,max_episodes=args.max_episodes)
    print(json.dumps({k:value[k] for k in ('status','total_frames','independent_layouts','eligible_for_training')}))
    return 0 if value['status']=='complete' else 2

if __name__=='__main__': raise SystemExit(main())
