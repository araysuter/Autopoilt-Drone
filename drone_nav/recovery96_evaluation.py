"""Registered autonomous recovery-v2 diagnostics, separate from old map96 scores.

Monitor covers all twenty baseline families. Full covers the same layouts under
three scenarios. Parent initialization and child use identical environment/task
semantics; neither evaluator consults an expert or a privileged route.
"""
from __future__ import annotations
import argparse
import json
import math
from pathlib import Path
import time
import numpy as np
from .attitude_collection import atomic_json, file_hash
from .slam96_collection import _inputs
from .velocity_collection import _json_value

MODEL_CONTRACT = 'recovery224-map3x96-gru512-localstate13-bodyxyyaw20hz-v2'
REGISTRATION = 'recovery96-all20-stoppedgoal-monitor20-full60-v1'
PURPOSE = 'consumed-development-diagnostic'
SCENARIOS = ('baseline','near-goal-overshoot','cross-track-late-correction')
STATUSES = ('success','collision','exit','timeout','invalid','wall-budget')
OUTCOME_POINTS = dict(success=1.,exit=.1,timeout=.05,collision=0.)


def evaluation_plan(suite='full'):
    from .recovery96_collection import flight_plan
    if suite not in ('monitor','full'): raise ValueError('Unknown evaluation suite')
    cases=flight_plan('development')
    return [row for row in cases if row['scenario']=='baseline'] if suite=='monitor' else cases


def summary(result):
    suite=result.get('suite');expected=evaluation_plan(suite)
    if (result.get('registration')!=REGISTRATION or result.get('contract')!=MODEL_CONTRACT
            or result.get('purpose')!=PURPOSE or result.get('split')!='development'
            or result.get('registered_plan')!=expected or result.get('sensor_profile') not in ('low-drift','legacy-stress')):
        raise ValueError('Recovery evaluation registration differs')
    rows=result['flights']
    if len(rows)>len(expected): raise ValueError('Too many evaluation flights')
    for index,row in enumerate(rows):
        if any(row.get(k)!=v for k,v in expected[index].items()) or row.get('status') not in STATUSES:
            raise ValueError('Recovery evaluation identity/order/status differs')
    if result.get('complete') is True and (len(rows)!=len(expected) or any(r['status']=='wall-budget' for r in rows)):
        raise ValueError('False complete recovery evaluation')
    counts={s:sum(r['status']==s for r in rows) for s in STATUSES}
    valid=result.get('complete') is True and len(rows)==len(expected) and not counts['invalid'] and not counts['wall-budget']
    scenarios=('baseline',) if suite=='monitor' else SCENARIOS
    rates={s:sum(r['status']=='success' for r in rows if r['scenario']==s)/20 for s in scenarios}
    indices={s:sum(OUTCOME_POINTS.get(r['status'],0.) for r in rows if r['scenario']==s)/20 for s in scenarios}
    score=(indices['baseline'] if suite=='monitor' else
           .7*indices['baseline']+.15*indices[SCENARIOS[1]]+.15*indices[SCENARIOS[2]]) if valid else None
    return dict(suite=suite,sensor_profile=result['sensor_profile'],complete=result.get('complete') is True,
        valid=valid,selectable=valid,expected_flights=len(expected),flights=len(rows),counts=counts,
        independent_layouts=len({r['layout_id'] for r in rows}),baseline_success_rate=rates['baseline'],
        scenario_success_rates=rates,scenario_indices=indices,score=score,composite=score,
        score_percent=None if score is None else score*100,composite_percent=None if score is None else score*100,
        outcome_points=OUTCOME_POINTS,score_definition='baseline_outcome_index_only' if suite=='monitor' else '0.7 baseline + 0.15 overshoot + 0.15 cross-track outcome index',
        epoch=result.get('epoch'),checkpoint_sha256=result.get('checkpoint_sha256'),role=result.get('role'),
        arrived_flights=sum(r.get('diagnostics',{}).get('arrived_any',False) for r in rows),
        goal_reverse_steps=sum(r.get('diagnostics',{}).get('near_goal_reverse_steps',0) for r in rows))


def _flight(env,act,case,*,deadline,clock=time.monotonic,max_steps=1200):
    obs=env.reset(seed=case['seed'],family=case['family'],scenario=case['scenario'])
    trace=[];status='timeout';error=None
    diagnostics=dict(arrived_any=False,near_goal_reverse_steps=0,moving_away_near_goal_steps=0)
    for index in range(max_steps):
        if clock()>=deadline: status='wall-budget';break
        try:
            inputs=_inputs(obs);timestamp=float(obs['timestamp'])
            if not math.isfinite(timestamp) or abs(timestamp-index*.05)>1e-8:
                raise ValueError('Noncausal pre-action timestamp')
            action=np.asarray(act(inputs),dtype=np.float32)
            if action.shape!=(3,) or not np.isfinite(action).all() or np.any(np.abs(action)>1.000001):
                raise ValueError('Invalid autonomous action')
            entry=dict(step=index,timestamp=timestamp,estimated_state=inputs['state'].tolist(),
                action=action.tolist(),occupied_cells=int(inputs['maps'][0].sum()),
                front_occupied_cells=int(inputs['maps'][0,:48,32:65].sum()))
            following,_,done,truncated,info=env.step(action)
            next_time=float(following['timestamp']);duration=next_time-timestamp
            short_collision=done and info.get('collision') and 0<duration<=.05+1e-8
            if not math.isfinite(next_time) or (not short_collision and abs(duration-.05)>1e-8):
                raise ValueError('Noncausal post-action timestamp')
            position=np.asarray(env.raw[:3],dtype=np.float64)
            velocity=np.asarray(env.raw[10:13],dtype=np.float64)
            goal=np.asarray(env.goal,dtype=np.float64)
            if any(x.shape!=(3,) or not np.isfinite(x).all() for x in (position,velocity,goal)):
                raise ValueError('Invalid privileged diagnostic state')
            distance=float(np.linalg.norm(goal-position));speed=float(np.linalg.norm(velocity))
            diagnostics['arrived_any'] |= distance<.22
            diagnostics['near_goal_reverse_steps'] += int(distance<2 and action[0]<-.05)
            diagnostics['moving_away_near_goal_steps'] += int(distance<2 and (position-goal)@velocity>0)
            entry['post_action_privileged_diagnostic']=dict(timestamp=next_time,world_position=position.tolist(),
                actual_goal=goal.tolist(),actual_distance_m=distance,actual_speed_m_s=speed,horizontal_speed_m_s=float(np.linalg.norm(velocity[:2])),goal_hold_steps=info.get('goal_hold_steps'),
                inside_goal=distance<.22,below_stop_speed=float(np.linalg.norm(velocity[:2]))<.08,
                success=bool(info.get('success')),collision=bool(info.get('collision')),
                out_of_bounds=bool(info.get('out_of_bounds')),altitude_violation=bool(info.get('altitude_violation')))
            trace.append(entry);obs=following
            if done or truncated:
                status=('collision' if info.get('collision') else 'exit' if
                    info.get('out_of_bounds') or info.get('altitude_violation') else
                    'success' if info.get('success') and done and not truncated else 'timeout')
                break
        except (ValueError,RuntimeError,FloatingPointError) as exc:
            status='invalid';error=f'{type(exc).__name__}: {exc}';break
    return {**case,'status':status,'error':error,'diagnostics':diagnostics,'trace':trace}


def evaluate_model(model,output,checkpoint_sha256,epoch,wall_seconds=1800.,*,suite='full',
                   sensor_profile='low-drift',role='child',env_factory=None,clock=time.monotonic,
                   progress=None,source_checkpoint_epoch=None):
    """Evaluate strict MPS weights; caller preserves RNG when inside training.

    Epoch zero denotes the weight-only parent initialization under the new task.
    Source checkpoint epoch must be reported separately by the caller.
    """
    import torch
    from .velocity_training import strict_mps
    from .recovery96_collection import source_identity
    strict_mps();cases=evaluation_plan(suite)
    if not math.isfinite(wall_seconds) or not 0<wall_seconds<=1800: raise ValueError('Bounded <=1800s evaluation required')
    if type(epoch) is not int or epoch<0 or role not in ('parent-initialization','child'):
        raise ValueError('Explicit initialization/child evaluation required')
    if epoch==0 and role!='parent-initialization': raise ValueError('Epoch zero requires initialization role')
    if sensor_profile not in ('low-drift','legacy-stress'): raise ValueError('Unknown sensor profile')
    if not isinstance(checkpoint_sha256,str) or len(checkpoint_sha256)!=64 or any(c not in '0123456789abcdef' for c in checkpoint_sha256):
        raise ValueError('Exact checkpoint SHA256 required')
    metadata=model.metadata();params=list(model.parameters())
    if metadata.get('model_contract')!=MODEL_CONTRACT or metadata.get('map_shape')!=[3,96,96]:
        raise ValueError('Recovery model contract differs')
    if not params or any(p.device.type!='mps' for p in params): raise ValueError('Model must already be on MPS')
    if any(not torch.isfinite(p).all().item() for p in params): raise ValueError('Nonfinite model parameters')
    output=Path(output);output.parent.mkdir(parents=True,exist_ok=True)
    with output.open('x') as stream: stream.write('{}\n')
    result=dict(contract=MODEL_CONTRACT,registration=REGISTRATION,purpose=PURPOSE,split='development',
        suite=suite,sensor_profile=sensor_profile,role=role,registered_plan=cases,checkpoint_sha256=checkpoint_sha256,
        epoch=epoch,source_checkpoint_epoch=source_checkpoint_epoch,source_hashes=source_identity(),evaluation_source_sha256=file_hash(Path(__file__)),
        task='arrival within .22m plus horizontal speed below .08m/s for one second',
        simulator_only=True,student_autonomous=True,teacher_used=False,map_mode='visible',
        privileged_diagnostics='post-action actual goal/state only; never actor inputs',
        comparison='new task and sensor profile; not comparable to map96-v1 scores',complete=False,flights=[])
    atomic_json(output,result)
    if env_factory is None:
        from .recovery96_env import RecoveryEnv
        env_factory=lambda **kw:RecoveryEnv(noise_profile=sensor_profile,**kw)
    deadline=clock()+wall_seconds;was_training=model.training;model.eval()
    try:
        for case in cases:
            if clock()>=deadline: break
            hidden=model.initial_state(1)
            def act(inputs):
                nonlocal hidden
                with torch.inference_mode():
                    action,hidden=model(torch.from_numpy(inputs['frames'][None]).to('mps'),
                        torch.from_numpy(inputs['state'][None]).to('mps'),
                        torch.from_numpy(inputs['maps'][None].astype(np.float32)).to('mps'),hidden)
                    return action[0].detach().cpu().numpy()
            max_steps=1200 if case['scenario']=='baseline' else 400
            env=env_factory(max_steps=max_steps)
            try:
                # Settings explicitly record the simulated noise assumptions.
                settings=_json_value(env.settings())
                if settings.get('noise_profile')!=sensor_profile:
                    raise ValueError('Evaluation environment noise profile differs')
                result.setdefault('environment_by_scenario',{})[case['scenario']]=settings
                row=_flight(env,act,case,deadline=deadline,clock=clock,max_steps=max_steps)
            finally: env.close()
            result['flights'].append(row)
            result['complete']=len(result['flights'])==len(cases) and not any(r['status']=='wall-budget' for r in result['flights'])
            result['summary']=summary(result);atomic_json(output,result)
            if progress: progress(result['summary'])
            print(json.dumps(dict(evaluation_epoch=epoch,suite=suite,episode_id=case['episode_id'],status=row['status'])),flush=True)
            if row['status']=='wall-budget': break
    except Exception as exc:
        result['error']=f'{type(exc).__name__}: {exc}';result['complete']=False;raise
    finally:
        model.train(was_training);result['summary']=summary(result);atomic_json(output,result)
    return result


def validate_checkpoint(saved,*,expected_source_hashes=None):
    from .recovery96_collection import source_identity
    expected=source_identity() if expected_source_hashes is None else expected_source_hashes
    metadata=saved.get('metadata',{});identity=saved.get('identity',{})
    if (saved.get('trained') is not True or type(saved.get('epoch')) is not int or saved['epoch']<1
            or metadata.get('model_contract')!=MODEL_CONTRACT or metadata.get('map_shape')!=[3,96,96]
            or identity.get('model_contract')!=MODEL_CONTRACT or identity.get('map_mode')!='visible'
            or identity.get('dataset_source_hashes')!=expected):
        raise ValueError('Trained recovery checkpoint source/input contract differs')
    return saved


def evaluate(output,checkpoint,wall_seconds=1800.,*,suite='full',sensor_profile='low-drift',parent_initialization=False):
    import torch
    from .velocity_training import strict_mps
    from .recovery96_model import RecoveryPolicy
    strict_mps();checkpoint=Path(checkpoint)
    saved=torch.load(checkpoint,map_location='cpu',weights_only=False)
    if parent_initialization:
        if (saved.get('trained') is not True or saved.get('metadata',{}).get('model_contract')!=
                'slam224-map3x96-gru512-localstate13-bodyxyyaw20hz-v1'):
            raise ValueError('Trained map96-v1 parent required')
    else: validate_checkpoint(saved)
    model=RecoveryPolicy().to('mps');model.load_state_dict(saved['model'],strict=True)
    result=evaluate_model(model,output,file_hash(checkpoint),0 if parent_initialization else saved['epoch'],
        wall_seconds,suite=suite,sensor_profile=sensor_profile,
        role='parent-initialization' if parent_initialization else 'child',source_checkpoint_epoch=saved['epoch'])
    result['source_checkpoint_epoch']=saved['epoch']
    atomic_json(Path(output),result)
    return result


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output',type=Path,required=True);p.add_argument('--checkpoint',type=Path,required=True)
    p.add_argument('--wall-seconds',type=float,default=1800);p.add_argument('--suite',choices=['monitor','full'],default='full')
    p.add_argument('--sensor-profile',choices=['low-drift','legacy-stress'],default='low-drift');p.add_argument('--parent-initialization',action='store_true')
    a=p.parse_args();result=evaluate(a.output,a.checkpoint,a.wall_seconds,suite=a.suite,
        sensor_profile=a.sensor_profile,parent_initialization=a.parent_initialization)
    print(json.dumps(summary(result)));return 0 if summary(result)['selectable'] else 2

if __name__=='__main__':raise SystemExit(main())
