"""Registered recovery-v2 stateful accuracy forks; bounded strict-MPS only."""
from __future__ import annotations
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import random
import subprocess
import time
import numpy as np
import torch
from . import recovery96_training as base
from .recovery96_model import RecoveryPolicy, MODEL_CONTRACT
from .recovery96_collection import PARENT_SHA256 as DATA_STUDENT_SHA256
from .levit_training import atomic_json,digest,swapouts
from .velocity_training import capture_checkpoint,strict_mps,verified_nas_path,mirror_file

TRAINER_CONTRACT='recovery96-accuracy-stateful-forks-b2micro1-cos50-v1'
PARENT_SHA256='34f8347c43a7df6c9de9b7f13f61d13b56a0396afac78810c4c8e53c256c902a'
ARMS=('control','gentle_lr','turn_finish_balance','hardcase_data')
SOURCE_FILES=tuple(sorted(set(base.SOURCE_FILES+('recovery96_sweep_training.py','recovery96_hardcases.py'))))


def arm_spec(arm):
    if arm not in ARMS: raise ValueError('Unknown registered accuracy arm')
    return dict(arm=arm,lr_scale=.25 if arm=='gentle_lr' else 1.,
        loss_weight_key='sweep_weight' if arm=='turn_finish_balance' else None,
        data_policy='replace_one_baseline_per_family' if arm=='hardcase_data' else 'original160',
        frame_weight_rule=('2 if abs(normalized target lateral)>.15 or abs(normalized target yaw)>.25 or (.22<=observed horizontal goal norm_m<=.6 and normalized target horizontal norm>.05); else1' if arm=='turn_finish_balance' else 'all valid frames weight1'))


def turn_finish_weights(episode):
    actions=episode['actions'];state=episode['state']
    if actions.ndim!=2 or actions.shape[1]!=3 or state.shape!=(len(actions),13):
        raise ValueError('Expected ordered action3/state13 frames')
    goal=torch.linalg.vector_norm(state[:,:2],dim=-1)
    finish=(goal>=.22)&(goal<=.6)&(torch.linalg.vector_norm(actions[:,:2],dim=-1)>.05)
    critical=(actions[:,1].abs()>.15)|(actions[:,2].abs()>.25)|finish
    return 1.+critical.to(torch.float32)


def select_training(base_flights,hard_flights,arm):
    """Replace one baseline per family; preserve the other three scenarios."""
    arm_spec(arm)
    if len(base_flights)!=160: raise ValueError('Registered base corpus requires160 flights')
    if arm!='hardcase_data': return list(base_flights)
    families=sorted({row['family'] for row in base_flights})
    if len(families)!=20 or len(hard_flights)!=20: raise ValueError('All20 families required')
    hard={row['family']:row for row in hard_flights}
    if set(hard)!=set(families): raise ValueError('Hardcase family coverage differs')
    removed=set()
    for family in families:
        candidates=[(index,row) for index,row in enumerate(base_flights) if row['family']==family and row['scenario']=='baseline']
        if len(candidates)!=2: raise ValueError('Expected exactlytwo original baseline flights per family')
        removed.add(min(candidates,key=lambda pair:pair[1]['episode_id'])[0])
    result=[row for index,row in enumerate(base_flights) if index not in removed]
    # These are full-route baseline flights for scenario balancing, with explicit
    # hardcase provenance retained in identity, rather than a fifth oversampled arm.
    result.extend({**row,'scenario':'baseline'} for row in hard_flights)
    if len(result)!=160: raise AssertionError('Replacement flight count changed')
    return result


def parameter_order(model):
    return [[name for name,_ in model.named_parameters() if name.startswith('backbone.')],
            [name for name,_ in model.named_parameters() if not name.startswith('backbone.')]]


def validate_learning_state(saved,model,*,parent=False,identity=None):
    if saved.get('metadata',{}).get('model_contract')!=MODEL_CONTRACT or saved.get('trained') is not True:
        raise ValueError('Trained recovery-v2 checkpoint required')
    if parent:
        if saved.get('epoch')!=10 or saved.get('identity',{}).get('trainer_contract')!=base.TRAINER_CONTRACT:
            raise ValueError('Registered completed parent epoch10 required')
    elif saved.get('identity')!=identity:
        raise ValueError('Exact within-arm source/data/recipe identity differs')
    expected=model.state_dict();incoming=saved.get('model',{})
    if incoming.keys()!=expected.keys(): raise ValueError('Model tensor keys differ')
    for name,target in expected.items():
        value=incoming[name]
        if not isinstance(value,torch.Tensor) or value.shape!=target.shape or value.dtype!=target.dtype or not torch.isfinite(value).all():
            raise ValueError('Invalid model tensor '+name)
    names=parameter_order(model);parameters=dict(model.named_parameters())
    optimizer=saved.get('optimizer',{});groups=optimizer.get('param_groups',[])
    if len(groups)!=2: raise ValueError('Expected canonical two-group AdamW')
    next_id=0;states=optimizer.get('state',{});rates=[]
    for group,order in zip(groups,names):
        ids=list(range(next_id,next_id+len(order)));next_id+=len(order)
        if group.get('params')!=ids: raise ValueError('Optimizer parameter order differs')
        if (group.get('weight_decay')!=1e-4 or tuple(group.get('betas',()))!=(.9,.999)
                or group.get('eps')!=1e-8 or group.get('amsgrad') is not False or group.get('maximize') is not False):
            raise ValueError('AdamW implementation/recipe differs')
        rate=group.get('lr')
        if not isinstance(rate,(int,float)) or not math.isfinite(rate) or rate<=0: raise ValueError('Invalid optimizer LR')
        rates.append(float(rate))
        for index,name in zip(ids,order):
            state=states.get(index,{})
            if set(state)!= {'step','exp_avg','exp_avg_sq'}: raise ValueError('AdamW state keys differ')
            for key in ('exp_avg','exp_avg_sq'):
                value=state[key];parameter=parameters[name]
                if value.shape!=parameter.shape or value.dtype!=parameter.dtype or not torch.isfinite(value).all():
                    raise ValueError('Invalid optimizer tensor '+name)
            step=state['step']
            if not isinstance(step,torch.Tensor) or step.numel()!=1 or not torch.isfinite(step).all() or step.item()<1:
                raise ValueError('Invalid optimizer step')
    if set(states)!=set(range(next_id)): raise ValueError('Unexpected optimizer state entries')
    for key in ('torch_rng','python_rng','numpy_rng','mps_rng'):
        if key not in saved: raise ValueError('Checkpoint missing RNG state')
    try:
        torch.Generator(device='cpu').set_state(saved['torch_rng'])
        random.Random().setstate(saved['python_rng'])
        np.random.RandomState().set_state(saved['numpy_rng'])
    except (ValueError,TypeError,RuntimeError) as error:
        raise ValueError('Invalid serialized RNG state') from error
    return rates


def apply_state(saved,model,optimizer,*,mps=True):
    if mps and saved.get('mps_rng') is None: raise ValueError('MPS parent RNG missing')
    model.load_state_dict(saved['model'],strict=True);optimizer.load_state_dict(saved['optimizer'])
    torch.set_rng_state(saved['torch_rng']);random.setstate(saved['python_rng']);np.random.set_state(saved['numpy_rng'])
    if mps: torch.mps.set_rng_state(saved['mps_rng'])


def fork_parent(saved,model,optimizer,*,mps=True):
    rates=validate_learning_state(saved,model,parent=True)
    apply_state(saved,model,optimizer,mps=mps)
    return dict(kind='stateful-fork-not-old-resume',parent_epoch=10,parent_lrs=rates,
                parameter_order=parameter_order(model),optimizer_transferred=True,rng_transferred=True)


def lr_factor(epoch):
    if type(epoch) is not int or not 1<=epoch<=50: raise ValueError('Sweep epochs1..50 required')
    return 1. if epoch<=5 else .1+.9*(1.+math.cos(math.pi*(epoch-5)/45.))/2.


def schedule(epoch):
    return dict(kind='parent-lr-flat5-cosine-to-point1-at50',total_epochs=50,last_epoch=epoch)


def set_epoch_lr(optimizer,parent_rates,arm,epoch):
    scale=arm_spec(arm)['lr_scale']*lr_factor(epoch)
    if len(parent_rates)!=len(optimizer.param_groups): raise ValueError('LR group mismatch')
    for group,rate in zip(optimizer.param_groups,parent_rates): group['lr']=rate*scale


def checkpoint(model,optimizer,identity,epoch,wall,*,mps=True):
    value=capture_checkpoint(model,optimizer,identity,epoch,wall,mps=mps)
    value['schedule']=schedule(epoch);value['parameter_order']=parameter_order(model)
    return value


def restore_checkpoint(saved,model,optimizer,identity,*,mps=True):
    rates=validate_learning_state(saved,model,identity=identity)
    epoch=saved.get('epoch');wall=saved.get('cumulative_wall_seconds')
    if (type(epoch) is not int or not 1<=epoch<=50 or saved.get('schedule')!=schedule(epoch)
        or saved.get('parameter_order')!=parameter_order(model)
        or not isinstance(wall,(int,float)) or not math.isfinite(wall) or wall<0):
        raise ValueError('Sweep resume schedule/counters/order differ')
    expected_rates=[rate*identity['arm_spec']['lr_scale']*lr_factor(epoch) for rate in identity['initialization']['parent_lrs']]
    if rates!=expected_rates: raise ValueError('Sweep checkpoint LR differs from registered schedule')
    apply_state(saved,model,optimizer,mps=mps)


def resume_preflight(model,optimizer,episodes,path,identity,*,guard=lambda:None,device='mps'):
    """Real logical B2/micro1 update plus exact file restore; restore entry state."""
    from .slam_training import assert_tree_close
    mps=device=='mps';mode=model.training
    original=capture_checkpoint(model,optimizer,identity,0,0.,mps=mps)
    probe=[{key:value[:min(16,len(row['actions']))] if isinstance(value,torch.Tensor) else value for key,value in row.items()} for row in episodes]
    path=Path(path)
    if path.exists(): raise ValueError('Preserve prior preflight artifact')
    def update():
        return base.train_batch(model,optimizer,probe,chunk_size=128,training=True,device=device,guard=guard,
            microbatch_size=1,loss_weight_key=identity['arm_spec']['loss_weight_key'])
    try:
        # Probe a registered first-epoch state even when invoked after a later
        # resume; the entry optimizer/RNG state is restored in finally.
        set_epoch_lr(optimizer,identity['initialization']['parent_lrs'],identity['arm_spec']['arm'],1)
        model.train();update()
        changed=[name for name,value in model.state_dict().items() if not torch.equal(original['model'][name],value.detach().cpu())]
        for prefix in ('backbone.','visual.','telemetry.','map_encoder.','memory.','control.'):
            if not any(name.startswith(prefix) for name in changed): raise RuntimeError('Preflight did not update '+prefix)
        torch.save(checkpoint(model,optimizer,identity,1,0.,mps=mps),path)
        metrics=update();expected=checkpoint(model,optimizer,identity,1,0.,mps=mps)
        restore_checkpoint(torch.load(path,map_location='cpu',weights_only=False),model,optimizer,identity,mps=mps)
        observed_metrics=update();observed=checkpoint(model,optimizer,identity,1,0.,mps=mps)
        for key in ('model','optimizer','torch_rng','mps_rng','python_rng','numpy_rng'): assert_tree_close(expected[key],observed[key])
        for key in metrics: np.testing.assert_allclose(metrics[key],observed_metrics[key],rtol=1e-5,atol=1e-6)
        return dict(passed=True,microbatch_size=1,batch_size=2,chunk_size=128,file_roundtrip=True,changed_parameters=changed)
    finally:
        apply_state(original,model,optimizer,mps=mps);model.train(mode);path.unlink(missing_ok=True)


def dataset_records(data,hard_data,arm,guard=lambda:None):
    from . import recovery96_hardcases as hard
    seen=set();records={};manifests={}
    for kind,root,loader in (('base',Path(data),base.manifest_records),('hard',Path(hard_data),hard.manifest_records)):
        for split in ('train','validation'):
            path=root/split/'manifest.json';manifests[kind+'_'+split]=digest(path)
            options={'expected_student_sha256':DATA_STUDENT_SHA256} if kind=='base' else {}
            rows=loader(path,split,seen,guard,**options)
            metadata=json.loads(path.read_text());lookup={row['directory']:row for row in metadata['episodes']}
            if metadata.get('injected_dependencies'): raise ValueError('Production corpus cannot use injected dependencies')
            for row in rows:
                registered=lookup[row['path'].parent.name]
                row.update(family=registered['family'],episode_id=registered['episode_id'],
                    scenario=registered['scenario'],corpus=kind)
            records[kind+'_'+split]=rows
    if (sum(row['frames'] for row in records['base_train'])!=47373
            or sum(row['frames'] for row in records['base_validation'])!=23616):
        raise ValueError('Registered immutable base frame counts differ')
    if len(records['base_validation'])!=80 or len(records['hard_validation'])!=20 or len(records['hard_train'])!=20:
        raise ValueError('Registered shared validation/hard flight counts differ')
    selected={'train':select_training(records['base_train'],records['hard_train'],arm),
        'validation':records['base_validation']+records['hard_validation']}
    return selected,manifests


def load_cache(records,guard=lambda:None):
    from .recovery96_collection import validate_episode_arrays
    from .recovery96_hardcases import validate_episode_arrays as validate_hard
    cache=[]
    for record in records:
        guard()
        if digest(record['path'])!=record['sha256']: raise ValueError('Corpus changed during RAM cache load')
        with np.load(record['path'],allow_pickle=False) as archive:
            raw={key:archive[key].copy() for key in archive.files}
        (validate_hard if record['corpus']=='hard' else validate_episode_arrays)(raw)
        if len(raw['actions'])!=record['frames']: raise ValueError('Ordered frame count differs')
        row={out:torch.from_numpy(raw[key]) for out,key in [('images','frames'),('state','state'),('maps','maps'),('actions','actions'),
            ('recovery','recovery'),('goal_capture','goal_capture')]}
        row['ordinary']=~row['recovery']
        row.update(scenario=record['scenario'],family=record['family'],episode_id=record['episode_id'],corpus=record['corpus'])
        cache.append(row)
    return cache


def source_identity():
    return {name:digest(Path(__file__).with_name(name)) for name in SOURCE_FILES}


def require_resume_evaluation(output,epoch,checksum,identity):
    if epoch%5: return
    from .recovery96_evaluation import summary
    path=Path(output)/f'evaluation-{epoch:03d}.json'
    if not path.exists(): raise RuntimeError('Full60 evaluation required before continuation')
    result=json.loads(path.read_text())
    if (result.get('epoch')!=epoch or result.get('checkpoint_sha256')!=checksum
        or result.get('suite')!='full' or result.get('sensor_profile')!='low-drift' or result.get('role')!='child'
        or result.get('source_hashes')!=identity['dataset_source_hashes']
        or result.get('evaluation_source_sha256')!=identity['source_sha256']['recovery96_evaluation.py']
        or not summary(result)['selectable']):
        raise RuntimeError('Full60 evaluation incomplete, invalid or mismatched')


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ('data','hard-data','parent','output','nas'): parser.add_argument('--'+name,type=Path,required=True)
    parser.add_argument('--parent-sha256',required=True);parser.add_argument('--arm',choices=ARMS,required=True)
    parser.add_argument('--epochs',type=int,choices=(5,50),required=True);parser.add_argument('--resume',type=Path)
    parser.add_argument('--wall-seconds',type=float,default=28800.)
    parser.add_argument('--seed',type=int,default=20261109)
    args=parser.parse_args(argv)
    if args.parent_sha256!=PARENT_SHA256 or digest(args.parent)!=PARENT_SHA256:
        raise ValueError('Registered recovery epoch10 parent SHA differs')
    if not math.isfinite(args.wall_seconds) or not 1<=args.wall_seconds<=28800: raise ValueError('Wall cap must be<=8hours')
    if args.epochs==50 and args.resume is None: raise ValueError('Fifty-epoch continuation requires selected pilot latest checkpoint')
    strict_mps();torch.mps.set_per_process_memory_fraction(.35)
    args.nas=verified_nas_path(args.nas)
    if args.output.resolve().is_relative_to(Path('/Volumes')): raise ValueError('Active work must remain local')
    args.output.mkdir(parents=True,exist_ok=True)
    if not args.resume and any(args.output.iterdir()): raise ValueError('Fresh arm requires empty output')
    prior=json.loads((args.output/'status.json').read_text()) if args.resume and (args.output/'status.json').exists() else {}
    started=time.monotonic();before=swapouts();cumulative=base.wall_watermark(prior.get('cumulative_wall_seconds',0.))
    epoch_done=0;identity_sha256=None;last_status=0.
    def elapsed(): return cumulative+time.monotonic()-started
    def guard():
        if elapsed()>=args.wall_seconds: raise RuntimeError('Cumulative sweep arm eight-hour wall cap reached')
        if swapouts()>before: raise RuntimeError('New swapouts; stopping accuracy arm')
    def status(**values):
        nonlocal last_status
        now=time.monotonic()
        if values.get('stage') in ('train','validation') and now-last_status<5: return
        last_status=now
        atomic_json(args.output/'status.json',dict(trainer_contract=TRAINER_CONTRACT,model_contract=MODEL_CONTRACT,
            simulator_only=True,device='mps',run_id=args.output.name,arm=args.arm,epochs=args.epochs,
            identity_sha256=identity_sha256,last_complete_epoch=epoch_done,cumulative_wall_seconds=elapsed(),**values))
    lock=args.output/'run.lock';descriptor=os.open(lock,os.O_CREAT|os.O_EXCL|os.O_WRONLY)
    os.write(descriptor,str(os.getpid()).encode());os.close(descriptor)
    try:
        status(stage='preparing');torch.set_num_threads(4)
        records,manifest_hashes=dataset_records(args.data,args.hard_data,args.arm,guard)
        ram=base.cache_plan(records,20.)
        if args.arm=='turn_finish_balance': ram['estimated_bytes']+=sum(row['frames'] for row in records['train'])*4
        if ram['estimated_bytes']>20*2**30: raise RuntimeError('Weighted RAM cache exceeds20GiB')
        ram.update(flight_counts={split:len(rows) for split,rows in records.items()},frame_counts={split:sum(row['frames'] for row in rows) for split,rows in records.items()})
        atomic_json(args.output/'ram-plan.json',ram)
        cache={split:load_cache(rows,guard) for split,rows in records.items()}
        if args.arm=='turn_finish_balance':
            for row in cache['train']: row['sweep_weight']=turn_finish_weights(row)
        source_hashes=source_identity()
        from .recovery96_collection import source_identity as dataset_sources
        identity=dict(trainer_contract=TRAINER_CONTRACT,model_contract=MODEL_CONTRACT,
            source_commit=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),
            source_sha256=source_hashes,dataset_source_hashes=dataset_sources(),manifests=manifest_hashes,
            parent_checkpoint_sha256=PARENT_SHA256,data_student_sha256=DATA_STUDENT_SHA256,
            arm_spec=arm_spec(args.arm),seed=args.seed,batch_size=2,microbatch_size=1,chunk_size=128,
            total_epochs=50,evaluation_every=5,evaluation_suite='full60',sensor_profile='low-drift',
            validation='immutable_base80_plus_new_hard20_unweighted_shared_all_arms',
            exposure={split:[dict(episode_id=row['episode_id'],sha256=row['sha256'],frames=row['frames'],corpus=row['corpus']) for row in rows] for split,rows in records.items()},
            recipe=dict(all_weights_trainable=True,batchnorm_running_statistics='frozen',optimizer='AdamW',clip_norm=1.,
                schedule='parent_lr_times_arm_scale_flat_epochs1to5_cosine_decay_to_point1_epoch50',
                diagnostics='unweighted valid-frame errors; logicalB2,micro1,T128; frame counts and optimizer updates reported'))
        model=RecoveryPolicy().to('mps');optimizer=base.optimizer_for(model)
        parent=torch.load(args.parent,map_location='cpu',weights_only=False)
        identity['initialization']=fork_parent(parent,model,optimizer);del parent
        identity_sha256=hashlib.sha256(json.dumps(identity,sort_keys=True,separators=(',',':')).encode()).hexdigest()
        if not all(parameter.requires_grad for parameter in model.parameters()): raise RuntimeError('All model weights must remain trainable')
        if args.resume:
            if prior.get('identity_sha256') not in (None,identity_sha256): raise ValueError('Runtime source/arm identity differs')
            latest=sorted(args.output.glob('epoch-*.pt'))
            if not latest or args.resume.resolve()!=latest[-1].resolve(): raise ValueError('Resume requires exact latest within-arm checkpoint')
            receipt=json.loads(args.resume.with_suffix('.json').read_text())
            checksum=digest(args.resume)
            if checksum!=receipt.get('checkpoint_sha256'): raise ValueError('Resume checkpoint hash differs')
            saved=torch.load(args.resume,map_location='cpu',weights_only=False)
            restore_checkpoint(saved,model,optimizer,identity)
            epoch_done=saved['epoch'];cumulative=base.wall_watermark(cumulative,saved['cumulative_wall_seconds'],receipt['cumulative_wall_seconds']);del saved
            require_resume_evaluation(args.output,epoch_done,checksum,identity)
            if epoch_done>=args.epochs: raise ValueError('Requested target must extend current branch')
        atomic_json(args.output/'identity.json',identity);mirror_file(args.output/'identity.json',args.nas)
        def audit():
            guard()
            if source_identity()!=source_hashes: raise RuntimeError('Pinned sweep source changed')
            for kind,root in (('base',args.data),('hard',args.hard_data)):
                for split in ('train','validation'):
                    if digest(root/split/'manifest.json')!=manifest_hashes[kind+'_'+split]: raise RuntimeError('Immutable manifest changed')
        audit()
        preflight=resume_preflight(model,optimizer,cache['train'][:2],args.output/'resume-preflight.pt',identity,guard=guard)
        preflight_path=args.output/('preflight.json' if not args.resume else f'preflight-resume-{epoch_done:03d}-{time.time_ns()}.json')
        atomic_json(preflight_path,preflight);mirror_file(preflight_path,args.nas)
        # The parent has one campaign-level matched full60 result. No arm repeats
        # that flyout or introduces a differently registered baseline here.
        if not args.resume:
            model.eval();totals=base.empty_totals()
            order=base.length_bucket_order(cache['validation'],2)
            for offset in range(0,len(order),2):
                value=base.train_batch(model,None,order[offset:offset+2],training=False,chunk_size=128,
                    microbatch_size=1,guard=guard)
                for key in totals: totals[key]+=value[key]
            initial=args.output/'initial-validation.json'
            atomic_json(initial,dict(parent_checkpoint_sha256=PARENT_SHA256,source_checkpoint_epoch=10,metrics=base.summarize(totals)))
            mirror_file(initial,args.nas)
        parent_rates=identity['initialization']['parent_lrs']
        for epoch in range(epoch_done+1,args.epochs+1):
            audit();set_epoch_lr(optimizer,parent_rates,args.arm,epoch);metrics={}
            for split in ('train','validation'):
                training=split=='train';model.train(training)
                order=base.balanced_order(cache[split],args.seed+epoch) if training else list(cache[split])
                order=base.length_bucket_order(order,2,args.seed+epoch if training else None)
                totals=base.empty_totals();split_started=time.monotonic()
                for offset in range(0,len(order),2):
                    value=base.train_batch(model,optimizer,order[offset:offset+2],chunk_size=128,training=training,
                        microbatch_size=1,loss_weight_key=identity['arm_spec']['loss_weight_key'] if training else None,guard=guard)
                    for key in totals: totals[key]+=value[key]
                    status(stage=split,epoch=epoch,episodes_done=min(offset+2,len(order)),episodes_total=len(order),
                        frames=totals['frames'],samples_per_second=totals['frames']/max(time.monotonic()-split_started,1e-9))
                metrics[split]=base.summarize(totals)
            audit();destination=args.output/f'epoch-{epoch:03d}.pt'
            if destination.exists(): raise RuntimeError('Preserve completed epoch artifact')
            temporary=destination.with_suffix('.tmp');torch.save(checkpoint(model,optimizer,identity,epoch,elapsed()),temporary);temporary.replace(destination)
            checksum=mirror_file(destination,args.nas)
            receipt=dict(epoch=epoch,metrics=metrics,checkpoint_sha256=checksum,nas_verified=True,
                cumulative_wall_seconds=elapsed(),new_swapouts=swapouts()-before,arm=args.arm,
                learning_rates=[group['lr'] for group in optimizer.param_groups],
                training_flights=len(cache['train']),validation_flights=len(cache['validation']))
            atomic_json(destination.with_suffix('.json'),receipt);mirror_file(destination.with_suffix('.json'),args.nas)
            epoch_done=epoch;latest=dict(epoch=epoch,checkpoint_sha256=checksum,path=str(destination))
            atomic_json(args.output/'latest.json',latest)
            best_validation=args.output/'best-validation.json'
            if not best_validation.exists() or metrics['validation']['mse']<json.loads(best_validation.read_text())['mse']:
                atomic_json(best_validation,dict(**latest,mse=metrics['validation']['mse']))
            print(json.dumps(receipt,allow_nan=False),flush=True)
            if epoch%5==0:
                audit();evaluation_path=args.output/f'evaluation-{epoch:03d}.json'
                def progress(value): guard();status(stage='evaluation',epoch=epoch,evaluation_progress=value,latest_checkpoint=latest)
                result=base.evaluation_preserving_rng(model,evaluation_path,checksum,epoch,
                    min(1800.,args.wall_seconds-elapsed()),progress=progress)
                audit();atomic_json(evaluation_path.with_suffix('.summary.json'),result)
                mirror_file(evaluation_path,args.nas);mirror_file(evaluation_path.with_suffix('.summary.json'),args.nas)
                if not result['selectable']: raise RuntimeError('Full60 evaluation incomplete/invalid; refusing blind continuation')
                candidate=dict(**latest,score=result['score'],collisions=result['counts'].get('collision',0),summary=result,evaluation_path=str(evaluation_path))
                best=args.output/'best-flight.json';old=json.loads(best.read_text()) if best.exists() else None
                if old is None or (candidate['score'],-candidate['collisions'])>(old['score'],-old['collisions']): atomic_json(best,candidate)
                status(stage='epoch-complete',epoch=epoch,latest_checkpoint=latest)
        status(stage='complete')
    except Exception as error:
        status(stage='stopped',reason=str(error));raise
    finally: lock.unlink(missing_ok=True)

if __name__=='__main__': main()
