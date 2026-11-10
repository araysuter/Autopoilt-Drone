"""Registered full-history learner mistakes, followed by qualified expert repair.

The unchanged recovery-v2 policy starts at the original full-route launch and
keeps its GRU history until takeover. Geometry guards and teacher labels are
privileged collection diagnostics; the student receives only RGB/state/map.
These fresh train/validation namespaces never consume development/final seeds.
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
from .velocity_collection import _json_value
from .slam96_collection import _inputs
from .recovery96_collection import (
    MODEL_CONTRACT, SHAPES, DTYPES, SOURCE_FILES as BASE_SOURCES,
    CACHE_BYTES_PER_FRAME, MAX_CACHE_BYTES, FrozenStudent, coverage, family_coverage,
    _save_manifest, _write_episode, _failed_episode,
    validate_episode_arrays as _validate_base_arrays)

SCHEMA='recovery96-full-history-guarded-hardcases-v1'
PARENT_SHA256='34f8347c43a7df6c9de9b7f13f61d13b56a0396afac78810c4c8e53c256c902a'
PARENT_EPOCH=10
SCENARIO='full-route-hardcase'
SOURCE_FILES=tuple(sorted(set(BASE_SOURCES+('recovery96_hardcases.py',))))
MAX_STUDENT_STEPS=800
MAX_FLIGHT_STEPS=1600
STALL_STEPS=40
STALL_PROGRESS_M=.03


def flight_plan(split):
    if split not in ('train','validation'): raise ValueError('Hardcases only register train/validation')
    start=1880000 if split=='train' else 1890000
    return [dict(episode_id=f'{split}-{i:02d}-hardcase',seed=start+i,family=family,
                 layout_id=f'{start+i}:{family}',scenario=SCENARIO)
            for i,family in enumerate(DIVERSE_FAMILIES)]


plan=flight_plan


def source_identity():
    return {name:file_hash(Path(__file__).with_name(name)) for name in SOURCE_FILES}


def parent_identity():
    return dict(sha256=PARENT_SHA256,epoch=PARENT_EPOCH,model_contract=MODEL_CONTRACT,trained=True)


class FrozenRecoveryStudent(FrozenStudent):
    """Exact epoch-ten recovery parent, MPS only; inherited causal forward API."""
    def __init__(self,checkpoint,sha256=PARENT_SHA256):
        import torch
        from .velocity_training import strict_mps
        from .recovery96_model import RecoveryPolicy
        strict_mps()
        checkpoint=Path(checkpoint)
        if sha256!=PARENT_SHA256 or file_hash(checkpoint)!=PARENT_SHA256:
            raise ValueError('Registered recovery parent SHA256 differs')
        saved=torch.load(checkpoint,map_location='cpu',weights_only=False)
        if (saved.get('trained') is not True or saved.get('epoch')!=PARENT_EPOCH
            or saved.get('metadata',{}).get('model_contract')!=MODEL_CONTRACT
            or saved.get('metadata',{}).get('map_shape')!=[3,96,96]
            or saved.get('identity',{}).get('model_contract')!=MODEL_CONTRACT):
            raise ValueError('Exact trained recovery-v2 epoch-ten parent required')
        self.model=RecoveryPolicy().to('mps')
        self.model.load_state_dict(saved['model'],strict=True)
        self.model.eval()
        if any(not torch.isfinite(p).all().item() for p in self.model.parameters()):
            raise ValueError('Nonfinite recovery parent parameters')
        self.identity=parent_identity()
        # _episode resets exactly once at the actual full-route flight origin.
        self.hidden=None


def stalled_near_goal(actual_distances,observed_distances):
    """Two seconds in the .22-.60 m band without 3 cm best progress."""
    for history in (actual_distances,observed_distances):
        if len(history)<STALL_STEPS: continue
        window=np.asarray(history[-STALL_STEPS:],dtype=np.float64)
        if (np.isfinite(window).all() and np.all((window>=.22)&(window<=.60))
            and window[0]-window.min()<STALL_PROGRESS_M):
            return True
    return False


def validate_episode_arrays(raw):
    """Existing recovery tensors/chronology, with a registered 800-step prefix."""
    if set(raw)!=set(SHAPES): raise ValueError('Hardcase array keys differ')
    # The shared validator's historical 40-step prefix cap does not apply here.
    # All its dtype/map/action/chronology checks still run on the original data.
    n=_validate_base_arrays({**raw,'behavior_student':np.zeros_like(raw['behavior_student'])})
    if np.asarray(raw['behavior_student']).dtype!=np.bool_ or raw['behavior_student'].shape!=(n,):
        raise ValueError('Hardcase behavior mask differs')
    if n>MAX_FLIGHT_STEPS: raise ValueError('Hardcase full-flight budget exceeded')
    prefix=int(raw['behavior_student'].sum())
    if (prefix>MAX_STUDENT_STEPS or not raw['behavior_student'][:prefix].all()
        or raw['behavior_student'][prefix:].any()):
        raise ValueError('Hardcase student behavior must be one continuous bounded prefix')
    return n


def _episode(env,expert,*,student,deadline,clock=time.monotonic,max_steps=MAX_FLIGHT_STEPS):
    columns={key:[] for key in SHAPES}; labels=[]; events=[]
    obs=env._observation(); student.reset()
    actual_history=[]; observed_history=[]
    takeover=False; info={}; error=None; terminated=truncated=wall=False
    for index in range(max_steps):
        if clock()>=deadline: wall=True; break
        inputs=_inputs(obs)
        timestamp=float(obs['timestamp'])
        clearance=float(env.teacher_clearance())
        actual_distance=float(np.linalg.norm(np.asarray(env.goal)-np.asarray(env.raw[:3])))
        observed_distance=float(np.linalg.norm(inputs['state'][:2]))
        if not all(math.isfinite(v) for v in (timestamp,clearance,actual_distance,observed_distance)):
            raise ValueError('Nonfinite hardcase observation/diagnostic')
        actual_history.append(actual_distance); observed_history.append(observed_distance)
        try:
            target,status=expert.action()
            target=np.asarray(target,dtype=np.float32)
            valid=(status.get('valid') is True and target.shape==(3,) and np.isfinite(target).all()
                   and np.all(np.abs(target)<=1.000001))
        except ValueError as exc:
            target,status,valid=np.zeros(3,np.float32),dict(valid=False,reason=str(exc)),False
        label=dict(step=index,timestamp=timestamp,valid=bool(valid),status=_json_value(status),
            transition_executed=False,label_policy='recovery_velocity_geometry_expert',
            teacher_clearance_m=clearance,actual_goal_distance_m=actual_distance,
            observed_goal_distance_m=observed_distance,privileged_diagnostics_only=True)
        labels.append(label)
        if not valid:
            error='invalid_expert_origin'; label['raw_action']=_json_value(target); break
        reason=None
        if not takeover:
            if clearance<=.70: reason='clearance_guard'
            elif stalled_near_goal(actual_history,observed_history): reason='stalled_near_goal'
            elif index>=MAX_STUDENT_STEPS: reason='student_40second_cap'
        if reason is not None:
            takeover=True
            events.append(dict(step=index,timestamp=timestamp,kind='expert_takeover',reason=reason,
                teacher_clearance_m=clearance,actual_goal_distance_m=actual_distance,
                observed_goal_distance_m=observed_distance))
        behavior_student=not takeover
        try:
            requested=np.asarray(student(inputs) if behavior_student else target,dtype=np.float32)
            if requested.shape!=(3,) or not np.isfinite(requested).all() or np.any(np.abs(requested)>1.000001):
                raise ValueError('Invalid hardcase behavior action')
        except (ValueError,RuntimeError) as exc:
            error=f'invalid_student_action: {exc}'; break
        following,_,terminated,truncated,info=env.step(requested)
        executed=np.asarray(info.get('applied_action',requested),dtype=np.float32)
        if executed.shape!=(3,) or not np.isfinite(executed).all(): raise ValueError('Invalid executed action')
        difference=float(np.linalg.norm(requested[:2]-target[:2]))
        correction=bool(takeover or inputs['state'][0]<-.05
                        or ((clearance<=1. or observed_distance<=1.5) and difference>.15))
        values={**inputs,'actions':target.copy(),'executed_actions':executed.copy(),
            'behavior_student':behavior_student,'timestamps':timestamp,'next_timestamps':float(following['timestamp']),
            'terminal':bool(terminated or truncated),'teacher_valid':True,
            'critical':bool(clearance<=1. or observed_distance<=1.5 or inputs['state'][0]<-.05),
            'recovery':correction,'goal_capture':bool(observed_distance<=1.5)}
        for key in columns: columns[key].append(values[key])
        label.update(transition_executed=True,behavior_policy='pinned_recovery_parent_student' if behavior_student
                     else 'recovery_velocity_geometry_expert',requested_behavior_action=requested.tolist())
        obs=following
        if terminated or truncated: break
    arrays={key:np.asarray(value,dtype=DTYPES[key]).reshape((-1,*SHAPES[key])) for key,value in columns.items()}
    student_steps=int(arrays['behavior_student'].sum())
    distance=info.get('distance'); speed=info.get('horizontal_speed')
    eligible=bool(student_steps>0 and info.get('success') and terminated and not truncated and not wall and not error
        and not any(info.get(k) for k in ('collision','out_of_bounds','altitude_violation'))
        and distance is not None and math.isfinite(distance) and distance<.22
        and speed is not None and math.isfinite(speed) and speed<.08 and info.get('goal_hold_steps',0)>=20)
    outcome={key:_json_value(info.get(key)) for key in ('success','collision','out_of_bounds','altitude_violation',
        'distance','horizontal_speed','goal_hold_steps')}
    outcome.update(terminated=bool(terminated),truncated=bool(truncated),wall_budget_reached=wall,error=error,
        student_steps=student_steps,expert_takeover=takeover,student_gru_resets=1,eligible_for_training=eligible)
    return arrays,labels,events,outcome


def _check_episode(root,row,require_eligible):
    if row.get('directory')!=row['episode_id'] or Path(row['episode_id']).name!=row['episode_id']:
        raise ValueError('Unsafe hardcase directory')
    directory=root/row['directory']
    if json.loads((directory/'episode.json').read_text())!=row: raise ValueError('Hardcase episode record differs')
    for name in ('arrays.npz','labels.json','events.json'):
        if file_hash(directory/name)!=row['files'][name]['sha256']: raise ValueError('Hardcase file hash differs')
    with np.load(directory/'arrays.npz',allow_pickle=False) as archive:
        raw={key:archive[key] for key in archive.files}
    n=validate_episode_arrays(raw)
    if n!=row['n'] or coverage(raw)!=row['coverage']: raise ValueError('Hardcase frame count/coverage differs')
    labels=json.loads((directory/'labels.json').read_text())
    executed=[r for r in labels if r.get('transition_executed')]
    if len(executed)!=n: raise ValueError('Hardcase expert label count differs')
    actual_history=[];observed_history=[];expected_takeover=None
    for i,label in enumerate(executed):
        student=bool(raw['behavior_student'][i])
        observed=float(np.linalg.norm(raw['state'][i,:2]))
        actual=label.get('actual_goal_distance_m')
        if actual is None or not math.isfinite(actual) or actual<0:
            raise ValueError('Invalid privileged hardcase diagnostic')
        if not math.isfinite(label.get('observed_goal_distance_m',float('nan'))) or abs(label['observed_goal_distance_m']-observed)>1e-6:
            raise ValueError('Hardcase observed distance diagnostic differs')
        actual_history.append(actual);observed_history.append(observed)
        if expected_takeover is None:
            reason=('clearance_guard' if label.get('teacher_clearance_m',0)<=.70 else
                    'stalled_near_goal' if stalled_near_goal(actual_history,observed_history) else
                    'student_40second_cap' if i>=MAX_STUDENT_STEPS else None)
            if reason is not None:expected_takeover=(i,reason)
        if student and expected_takeover is not None:raise ValueError('Hardcase missed required expert guard')
        if (label.get('step')!=i or label.get('valid') is not True or label.get('status',{}).get('valid') is not True
            or abs(label['timestamp']-raw['timestamps'][i])>1e-8
            or label.get('label_policy')!='recovery_velocity_geometry_expert'
            or label.get('behavior_policy')!=('pinned_recovery_parent_student' if student else 'recovery_velocity_geometry_expert')
            or (student and label.get('teacher_clearance_m',0)<=.70)
            or not np.allclose(label['requested_behavior_action'],raw['executed_actions'][i],rtol=0,atol=1e-6)):
            raise ValueError('Hardcase causal teacher/behavior provenance differs')
    expert_mask=~raw['behavior_student']
    if not np.allclose(raw['actions'][expert_mask],raw['executed_actions'][expert_mask],rtol=0,atol=1e-6):
        raise ValueError('Hardcase expert behavior/target differs')
    if not raw['recovery'][expert_mask].all(): raise ValueError('Hardcase takeover correction mask differs')
    events=json.loads((directory/'events.json').read_text())
    student_steps=int(raw['behavior_student'].sum())
    if events:
        if (len(events)!=1 or events[0].get('kind')!='expert_takeover' or events[0].get('step')!=student_steps
            or student_steps>=n or abs(events[0].get('timestamp',-1)-raw['timestamps'][student_steps])>1e-8
            or expected_takeover!=(student_steps,events[0].get('reason'))):
            raise ValueError('Hardcase takeover event differs')
    elif student_steps!=n or expected_takeover is not None: raise ValueError('Hardcase missing takeover event')
    if require_eligible and row.get('eligible_for_training') is not True: raise ValueError('Ineligible hardcase flight')
    if row.get('eligible_for_training') is True:
        outcome=row['outcome']
        if (not n or not student_steps or len(labels)!=n or not raw['terminal'][-1]
            or outcome.get('success') is not True or outcome.get('terminated') is not True
            or outcome.get('eligible_for_training') is not True or outcome.get('student_steps')!=student_steps
            or outcome.get('expert_takeover')!=bool(events) or outcome.get('student_gru_resets')!=1
            or any(outcome.get(k) for k in ('collision','out_of_bounds','altitude_violation','truncated','error','wall_budget_reached'))
            or outcome.get('distance') is None or not math.isfinite(outcome['distance']) or outcome['distance']>=.22
            or outcome.get('horizontal_speed') is None or not math.isfinite(outcome['horizontal_speed']) or outcome['horizontal_speed']>=.08
            or outcome.get('goal_hold_steps',0)<20
            or abs(raw['next_timestamps'][-1]-raw['timestamps'][-1]-.05)>1e-8):
            raise ValueError('Hardcase successful hold qualification differs')


def validate_manifest(path,*,split=None,require_complete=True,expected_source_hashes=None):
    path=Path(path)
    if path.is_dir(): path/='manifest.json'
    root=path.parent
    if file_hash(path)!=json.loads((root/'manifest.sha256.json').read_text())['sha256']:
        raise ValueError('Hardcase manifest hash differs')
    value=json.loads(path.read_text())
    if (value.get('schema')!=SCHEMA or value.get('contract')!=MODEL_CONTRACT or value.get('model_contract')!=MODEL_CONTRACT
        or value.get('split') not in ('train','validation') or value.get('student_identity')!=parent_identity()):
        raise ValueError('Hardcase contract/split/parent differs')
    if split is not None and split!=value['split']: raise ValueError('Hardcase requested split differs')
    expected=flight_plan(value['split'])
    if value.get('registered_plan')!=expected: raise ValueError('Hardcase registered plan differs')
    if set(value['source_hashes'])!=set(SOURCE_FILES): raise ValueError('Hardcase source set differs')
    if expected_source_hashes is not None and value['source_hashes']!=expected_source_hashes:
        raise ValueError('Pinned hardcase source differs')
    for name,sha in value['source_hashes'].items():
        if file_hash(root/'source-snapshot'/name)!=sha: raise ValueError('Hardcase source snapshot differs')
    if not value.get('injected_dependencies') and (require_complete or value.get('environment')):
        env=value.get('environment',{})
        if (env.get('contract')!=MODEL_CONTRACT or env.get('noise_profile')!='low-drift'
            or env.get('observation_contract')!='simulated-lowdrift-vio-localgoal13-visibledepth-map3x96-v2'):
            raise ValueError('Hardcase sensor/environment differs')
    rows=value['episodes']
    for index,row in enumerate(rows):
        if index>=len(expected) or any(row.get(k)!=v for k,v in expected[index].items()):
            raise ValueError('Hardcase identity/order/layout differs')
        _check_episode(root,row,require_complete)
    for attempt in value.get('interrupted_attempts',[]):
        at=Path(attempt['path'])
        if at.is_absolute() or '..' in at.parts or not attempt['record']['outcome'].get('wall_budget_reached'):
            raise ValueError('Invalid hardcase interrupted attempt')
        _check_episode(root/at.parent,attempt['record'],False)
    total=sum(row['n'] for row in rows)
    if (value.get('total_frames')!=total or value.get('independent_layouts')!=len({r['layout_id'] for r in rows})
        or value.get('training_cache_bytes_estimate')!=total*CACHE_BYTES_PER_FRAME
        or value.get('family_coverage')!=family_coverage(rows)):
        raise ValueError('Hardcase aggregate counts differ')
    if require_complete and (value.get('status')!='complete' or value.get('eligible_for_training') is not True
        or value.get('injected_dependencies') or len(rows)!=20 or total*CACHE_BYTES_PER_FRAME>MAX_CACHE_BYTES):
        raise ValueError('Incomplete/unqualified hardcase dataset')
    return value


def manifest_records(path,split,seen,guard=lambda:None):
    """Training ingress: qualified, hash-checked ordered full flights only."""
    value=validate_manifest(path,split=split,expected_source_hashes=source_identity())
    path=Path(path); root=path if path.is_dir() else path.parent
    records=[]; seeds=set()
    for row in value['episodes']:
        guard()
        if row['seed'] in seen: raise ValueError('Hardcase train/validation/base layout overlap')
        source=(root/row['directory']/'arrays.npz').resolve()
        if not source.is_relative_to(root.resolve()): raise ValueError('Hardcase arrays escape dataset')
        records.append(dict(path=source,frames=row['n'],seed=row['seed'],scenario=SCENARIO,
                            sha256=row['files']['arrays.npz']['sha256']))
        seeds.add(row['seed'])
    seen.update(seeds)
    return records


def collect(output,split='train',wall_seconds=7200.,*,resume=False,student_checkpoint=None,
            student_sha256=PARENT_SHA256,student_policy=None,env_factory=None,expert_factory=None,
            max_episodes=None,clock=time.monotonic):
    if split not in ('train','validation'): raise ValueError('Hardcase collection only permits train/validation')
    if not math.isfinite(wall_seconds) or not 0<wall_seconds<=7200: raise ValueError('Hardcase wall bound <=7200 required')
    if max_episodes is not None and (type(max_episodes) is not int or max_episodes<1): raise ValueError('Invalid episode bound')
    if student_sha256!=PARENT_SHA256: raise ValueError('Hardcase registered parent SHA256 differs')
    injected=student_policy is not None or env_factory is not None or expert_factory is not None
    output=Path(output).resolve()
    if output.is_relative_to(Path('/Volumes')): raise ValueError('Collect locally; verify NAS separately before mirroring')
    if student_policy is None:
        if student_checkpoint is None: raise ValueError('Pinned recovery student checkpoint required')
        student_policy=FrozenRecoveryStudent(student_checkpoint,student_sha256)
    if student_policy.identity!=parent_identity(): raise ValueError('Hardcase student identity differs')
    if resume:
        value=validate_manifest(output,split=split,require_complete=False,expected_source_hashes=source_identity())
        if value['injected_dependencies']!=injected: raise ValueError('Hardcase resume dependency identity differs')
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
            registered_plan=flight_plan(split),source_hashes=sources,student_identity=parent_identity(),
            injected_dependencies=injected,simulator_only=True,episodes=[],interrupted_attempts=[],
            collection=dict(student_inputs=['frame','state','map'],label_timing='preaction_actual_state',
                initial_scenario='original full-route baseline; no late reset',student_gru='reset once at flight launch; continuous student prefix',
                maximum_student_steps=MAX_STUDENT_STEPS,maximum_flight_steps=MAX_FLIGHT_STEPS,
                takeover_clearance_m=.70,near_goal_stall_band_m=[.22,.60],near_goal_stall_steps=STALL_STEPS,
                near_goal_progress_m=STALL_PROGRESS_M,cache_bytes_per_frame=CACHE_BYTES_PER_FRAME,
                maximum_combined_training_cache_bytes=MAX_CACHE_BYTES,protected_namespaces=[[1840000,1880000]]))
    value.update(status='collecting',eligible_for_training=False); value.pop('error',None)
    _save_manifest(output,value)
    if env_factory is None or expert_factory is None:
        from .recovery96_env import RecoveryEnv,RecoveryExpert
        env_factory=env_factory or RecoveryEnv; expert_factory=expert_factory or RecoveryExpert
    deadline=clock()+wall_seconds; collected=0
    try:
        for item in flight_plan(split)[len(value['episodes']):]:
            if clock()>=deadline or (max_episodes is not None and collected>=max_episodes): break
            env=env_factory(max_steps=MAX_FLIGHT_STEPS)
            try:
                try: env.reset(seed=item['seed'],family=item['family'],scenario='baseline')
                except ValueError as exc:
                    arrays,labels,events,outcome=_failed_episode(exc)
                    outcome.update(student_gru_resets=0)
                else:
                    settings=_json_value(env.settings())
                    if value.get('environment',settings)!=settings: raise ValueError('Hardcase environment settings changed')
                    value['environment']=settings
                    arrays,labels,events,outcome=_episode(env,expert_factory(env),student=student_policy,
                        deadline=deadline,clock=clock)
                    outcome['initial_scenario']=_json_value(getattr(env,'initial_scenario',{}))
            finally: env.close()
            row=_write_episode(output,item,arrays,labels,events,outcome)
            value['episodes'].append(row); collected+=1; _save_manifest(output,value)
            print(json.dumps({k:row[k] for k in ('episode_id','n','eligible_for_training','coverage')}),flush=True)
            if outcome['wall_budget_reached']: break
        full=len(value['episodes'])==20
        eligible=bool(full and not injected and all(r['eligible_for_training'] for r in value['episodes'])
                      and sum(r['n'] for r in value['episodes'])*CACHE_BYTES_PER_FRAME<=MAX_CACHE_BYTES)
        if source_identity()!=value['source_hashes']: raise ValueError('Hardcase source changed during collection')
        value.update(status='complete' if eligible else 'failed' if full else 'incomplete',eligible_for_training=eligible)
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
    parser.add_argument('--wall-seconds',type=float,default=7200.)
    parser.add_argument('--student-checkpoint',type=Path,required=True)
    parser.add_argument('--student-sha256',default=PARENT_SHA256)
    parser.add_argument('--resume',action='store_true'); parser.add_argument('--max-episodes',type=int)
    args=parser.parse_args()
    result=collect(args.output,args.split,args.wall_seconds,resume=args.resume,student_checkpoint=args.student_checkpoint,
        student_sha256=args.student_sha256,max_episodes=args.max_episodes)
    print(json.dumps({k:result[k] for k in ('status','total_frames','training_cache_bytes_estimate')}))
    return 0 if result['status']=='complete' else 2

if __name__=='__main__': raise SystemExit(main())
