"""Autonomous map96 development diagnostics; never reserved final evaluation.

Estimated telemetry/maps are actor inputs. World poses are recorded only after
an action for explicitly privileged diagnostics and never fed to the actor.
"""
from __future__ import annotations
import argparse
import json
import math
from pathlib import Path
import time
import numpy as np
from .attitude_collection import atomic_json, file_hash
from .slam96_collection import MODEL_CONTRACT, flight_plan, source_identity, _inputs

REGISTRATION = 'slam96-development-autonomous-24flight-v1'
PURPOSE = 'consumed-development-diagnostic'
STATUSES = ('success','collision','exit','timeout','invalid','wall-budget')
DISTURBANCES = ('baseline','lateral-velocity','heading-overshoot')
OUTCOME_POINTS = dict(success=1., exit=.1, timeout=.05, collision=0.)


def summary(result):
    """Validate the 24-flight suite; score 70% navigation/30% balanced recovery.

    Per-flight established index points: success=1, exit=.1, timeout=.05,
    collision=0. Invalid/incomplete results have no selectable score. This new
    24-flight suite is distinct from historical 16-flight development results.
    """
    if (result.get('registration')!=REGISTRATION or result.get('contract')!=MODEL_CONTRACT
            or result.get('purpose')!=PURPOSE or result.get('split')!='development'
            or result.get('registered_plan')!=flight_plan('development')):
        raise ValueError('Development registration differs')
    expected=flight_plan('development')
    rows=result['flights']
    if len(rows)>len(expected): raise ValueError('Too many development flights')
    for index,row in enumerate(rows):
        if any(row.get(k)!=v for k,v in expected[index].items()) or row.get('status') not in STATUSES:
            raise ValueError('Development case identity/order/status differs')
    if result.get('complete') is True and (len(rows)!=24 or any(r['status']=='wall-budget' for r in rows)):
        raise ValueError('Complete development result differs')
    counts={status:sum(row['status']==status for row in rows) for status in STATUSES}
    valid=(result.get('complete') is True and len(rows)==24 and not counts['invalid'] and not counts['wall-budget'])
    rates={kind:(sum(row['status']=='success' for row in rows if row['disturbance']==kind)/8.)
           for kind in DISTURBANCES}
    recovery=(rates['lateral-velocity']+rates['heading-overshoot'])/2
    points={kind:sum(OUTCOME_POINTS.get(row['status'],0.) for row in rows if row['disturbance']==kind)/8.
            for kind in DISTURBANCES}
    recovery_points=(points['lateral-velocity']+points['heading-overshoot'])/2
    score=.7*points['baseline']+.3*recovery_points if valid else None
    return dict(complete=result.get('complete') is True, valid=valid, selectable=valid,
                expected_flights=24, flights=len(rows), independent_layouts=len({r['layout_id'] for r in rows}),
                counts=counts, baseline_success_rate=rates['baseline'],
                recovery_success_rates={k:rates[k] for k in DISTURBANCES[1:]},
                balanced_recovery_success_rate=recovery,
                navigation_score=points['baseline'],
                recovery_scores={k:points[k] for k in DISTURBANCES[1:]},
                balanced_recovery_score=recovery_points, outcome_points=OUTCOME_POINTS.copy(),
                comparison_scope='new 24-flight suite; not directly comparable to historical 16-flight curve',
                composite=score, score_percent=None if score is None else score*100,
                composite_percent=None if score is None else score*100,
                score=score, epoch=result.get('epoch'),checkpoint_sha256=result.get('checkpoint_sha256'))


def _flight(env, act, case, *, deadline, clock=time.monotonic, perturb=None, max_steps=1200):
    if perturb is None:
        from .velocity_control import perturb_velocity_env, EVALUATION_DISTURBANCE_CONTRACT
        def perturb(env, kind):
            return perturb_velocity_env(env,kind,semantics=EVALUATION_DISTURBANCE_CONTRACT)
    obs=env.reset(seed=case['seed'],family=case['family'])
    trace=[]
    status='timeout'
    error=None
    applied=case['disturbance']=='baseline'
    for index in range(max_steps):
        if clock()>=deadline:
            status='wall-budget'
            break
        try:
            if not applied and index==40:
                obs=perturb(env,case['disturbance'])
                applied=True
            inputs=_inputs(obs)
            timestamp=float(obs['timestamp'])
            if not math.isfinite(timestamp) or abs(timestamp-index*.05)>1e-8:
                raise ValueError('Noncausal evaluation timestamp')
            action=np.asarray(act(inputs),dtype=np.float32)
            if action.shape!=(3,) or not np.isfinite(action).all() or np.any(np.abs(action)>1.000001):
                raise ValueError('Invalid autonomous action')
            # At step t this map includes only observations through t, copied before stepping.
            entry=dict(step=index,timestamp=timestamp,estimated_state=inputs['state'].tolist(),
                       action=action.tolist(),occupied_cells=int(inputs['maps'][0].sum()),
                       front_occupied_cells=int(inputs['maps'][0,:48,32:65].sum()),
                       map_shape=[3,96,96],disturbance_applied=applied)
            following,_,done,truncated,info=env.step(action)
            next_timestamp=float(following['timestamp'])
            duration=next_timestamp-timestamp
            early_collision=bool(done and info.get('collision'))
            valid_duration=(0<duration<=.05+1e-8) if early_collision else abs(duration-.05)<=1e-8
            if not math.isfinite(next_timestamp) or not valid_duration:
                raise ValueError('Noncausal post-action timestamp')
            pose=np.asarray(env.raw[:3],dtype=np.float64)
            if pose.shape!=(3,) or not np.isfinite(pose).all(): raise ValueError('Nonfinite diagnostic pose')
            entry['post_action_privileged_diagnostic']=dict(timestamp=next_timestamp,
                world_position=pose.tolist(),success=bool(info.get('success')),
                collision=bool(info.get('collision')),out_of_bounds=bool(info.get('out_of_bounds')),
                altitude_violation=bool(info.get('altitude_violation')))
            trace.append(entry)
            obs=following
            if done or truncated:
                status=('collision' if info.get('collision') else 'exit' if
                    info.get('out_of_bounds') or info.get('altitude_violation') else
                    'success' if info.get('success') and done and not truncated else 'timeout')
                if status=='success' and not applied:
                    status='invalid'
                    error='Finished before required recovery disturbance'
                break
        except (ValueError,RuntimeError,FloatingPointError) as exc:
            status='invalid'
            error=f'{type(exc).__name__}: {exc}'
            break
    return {**case,'status':status,'error':error,'disturbance_applied':applied,'trace':trace}


def evaluate_model(model, output, checkpoint_sha256, epoch, wall_seconds=1200., *,
                   env_factory=None, clock=time.monotonic):
    """Evaluate an existing strict-MPS model, restoring its train/eval mode.

    The caller owns RNG capture/restore when this is used inside training.
    Each flight resets only recurrent state; no teacher or privileged route runs.
    """
    import torch
    from .velocity_training import strict_mps
    strict_mps()
    if not math.isfinite(wall_seconds) or not 0<wall_seconds<=1200:
        raise ValueError('Development evaluation requires <=1200 seconds')
    if type(epoch) is not int or epoch<1: raise ValueError('Completed trained epoch required')
    if (not isinstance(checkpoint_sha256,str) or len(checkpoint_sha256)!=64
            or any(c not in '0123456789abcdef' for c in checkpoint_sha256)):
        raise ValueError('Exact checkpoint SHA256 required')
    metadata=model.metadata()
    if metadata.get('model_contract')!=MODEL_CONTRACT or metadata.get('map_shape')!=[3,96,96]:
        raise ValueError('Map96 model input contract differs')
    params=list(model.parameters())
    if not params or any(p.device.type!='mps' for p in params): raise ValueError('Model must already be on MPS')
    if any(not torch.isfinite(p).all().item() for p in params): raise ValueError('Nonfinite model parameters')
    output=Path(output)
    output.parent.mkdir(parents=True,exist_ok=True)
    # Reserve before running; never overwrite an earlier evaluation artifact.
    with output.open('x') as stream: stream.write('{}\n')
    result=dict(contract=MODEL_CONTRACT,registration=REGISTRATION,purpose=PURPOSE,
                split='development',registered_plan=flight_plan('development'),
                checkpoint_sha256=checkpoint_sha256,epoch=epoch,source_hashes=source_identity(),
                evaluation_source_sha256=file_hash(Path(__file__)),map_mode='visible',
                simulator_only=True,student_autonomous=True,teacher_used=False,
                privileged_diagnostics='post-action world poses only; never actor inputs',
                disturbance_semantics='physical-contact-no-route-guard-v2',
                score_definition='success=1,exit=.1,timeout=.05,collision=0; 0.7 baseline family macro points + 0.3 equal recovery-kind family macro points; new24 suite distinct from old16',
                complete=False,flights=[])
    atomic_json(output,result)
    if env_factory is None:
        from .slam96_env import SlamEnv
        env_factory=SlamEnv
    deadline=clock()+wall_seconds
    was_training=model.training
    model.eval()
    try:
        for case in flight_plan('development'):
            if clock()>=deadline: break
            hidden=model.initial_state(1)
            def act(inputs):
                nonlocal hidden
                with torch.inference_mode():
                    action,hidden=model(torch.from_numpy(inputs['frames'][None]).to('mps'),
                        torch.from_numpy(inputs['state'][None]).to('mps'),
                        torch.from_numpy(inputs['maps'][None].astype(np.float32)).to('mps'),hidden)
                    return action[0].detach().cpu().numpy()
            env=env_factory(max_steps=1200)
            try: row=_flight(env,act,case,deadline=deadline,clock=clock)
            finally: env.close()
            result['flights'].append(row)
            result['complete']=len(result['flights'])==24 and not any(r['status']=='wall-budget' for r in result['flights'])
            result['summary']=summary(result)
            atomic_json(output,result)
            print(json.dumps(dict(evaluation_epoch=epoch,episode_id=case['episode_id'],status=row['status'])),flush=True)
            if row['status']=='wall-budget': break
    except Exception as exc:
        result['error']=f'{type(exc).__name__}: {exc}'
        result['complete']=False
        raise
    finally:
        model.train(was_training)
        result['summary']=summary(result)
        atomic_json(output,result)
    return result


def validate_checkpoint(saved, *, expected_source_hashes=None):
    """Reject old contracts, untrained initialization, ablations and source drift."""
    metadata=saved.get('metadata',{})
    identity=saved.get('identity',{})
    expected=source_identity() if expected_source_hashes is None else expected_source_hashes
    if (saved.get('trained') is not True or type(saved.get('epoch')) is not int or saved['epoch']<1
            or metadata.get('model_contract')!=MODEL_CONTRACT or metadata.get('map_shape')!=[3,96,96]
            or identity.get('model_contract')!=MODEL_CONTRACT or identity.get('map_mode')!='visible'
            or identity.get('dataset_source_hashes')!=expected):
        raise ValueError('Trained checkpoint input/source contract differs')
    return saved


def evaluate(output, checkpoint, wall_seconds=1200.):
    import torch
    from .velocity_training import strict_mps
    from .slam96_model import SlamVelocityPolicy
    strict_mps()
    checkpoint=Path(checkpoint)
    saved=torch.load(checkpoint,map_location='cpu',weights_only=False)
    validate_checkpoint(saved)
    model=SlamVelocityPolicy().to('mps')
    model.load_state_dict(saved['model'],strict=True)
    return evaluate_model(model,output,file_hash(checkpoint),saved['epoch'],wall_seconds)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--wall-seconds',type=float,default=1200.)
    args=parser.parse_args()
    result=evaluate(args.output,args.checkpoint,args.wall_seconds)
    print(json.dumps(summary(result)))
    return 0 if summary(result)['selectable'] else 2

if __name__=='__main__': raise SystemExit(main())
