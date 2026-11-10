"""Separate recovery-task weight-only warmstart; bounded strict-MPS training."""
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
from .recovery96_model import MODEL_CONTRACT, RecoveryPolicy, load_map96_warmstart
from .levit_training import atomic_json, digest, swapouts
from .velocity_training import (strict_mps, capture_checkpoint,
    verified_nas_path, mirror_file)

TRAINER_CONTRACT = 'recovery96-scenario-balanced-fullflight-unweighted-warmcos50-v2'
SOURCE_FILES = ('recovery96_training.py','recovery96_collection.py','recovery96_model.py','recovery96_env.py','slam96_model.py','slam96_env.py','slam_model.py','slam_training.py',
                'velocity_training.py','velocity_model.py','levit_training.py','recovery96_evaluation.py')


def finite_gradients(model):
    gradients=[(name,p.grad) for name,p in model.named_parameters() if p.requires_grad]
    missing=[name for name,grad in gradients if grad is None]
    if missing: raise RuntimeError(f'Trainable parameters without gradients: {missing}')
    if not torch.stack([torch.isfinite(grad).all() for _,grad in gradients]).all().item():
        raise RuntimeError('Nonfinite map96 gradients')


def evaluation_preserving_rng(model, output, checksum, epoch, wall_seconds, progress=None, source_checkpoint_epoch=None):
    from .recovery96_evaluation import evaluate_model, summary
    state=(random.getstate(),np.random.get_state(),torch.get_rng_state(),torch.mps.get_rng_state())
    mode=model.training
    try:
        return summary(evaluate_model(model,output,checksum,epoch,wall_seconds=wall_seconds,suite='full',role='parent-initialization' if epoch==0 else 'child',progress=progress,source_checkpoint_epoch=source_checkpoint_epoch))
    finally:
        random.setstate(state[0]);np.random.set_state(state[1]);torch.set_rng_state(state[2]);torch.mps.set_rng_state(state[3])
        model.train(mode)


def empty_totals():
    result=dict(squared=np.zeros(3),frames=0,updates=0)
    for group in ('ordinary','recovery','goal_capture'):
        result[group+'_squared']=np.zeros(3);result[group+'_frames']=0
    return result


def balanced_order(episodes, seed):
    """Equal flight draws per registered scenario; never shuffle within flights.

    Groups are oversampled deterministically to the largest group size. With a
    registered balanced corpus each original flight is exposed once per epoch.
    """
    groups={}
    for episode in episodes:groups.setdefault(episode['scenario'],[]).append(episode)
    if not groups:raise ValueError('Empty training scenarios')
    rng=random.Random(seed);maximum=max(map(len,groups.values()));result=[]
    for name in sorted(groups):
        group=list(groups[name]);rng.shuffle(group)
        result.extend(group[i%len(group)] for i in range(maximum))
    rng.shuffle(result)
    return result


def length_bucket_order(episodes,batch_size,seed=None):
    """Pair neighboring flight lengths, then shuffle complete training batches.

    Only flight order changes. A short final batch stays last so flattening and
    re-slicing cannot accidentally mix its neighbors into a different batch.
    """
    if type(batch_size) is not int or batch_size<1:raise ValueError('Positive batch size required')
    ordered=sorted(episodes,key=lambda episode:len(episode['actions']))
    stop=len(ordered)//batch_size*batch_size
    batches=[ordered[i:i+batch_size] for i in range(0,stop,batch_size)]
    if seed is not None:random.Random(seed).shuffle(batches)
    return [episode for batch in batches for episode in batch]+ordered[stop:]


def train_batch(model,opt,episodes,*,chunk_size=128,training,device='mps',guard=lambda:None,
                microbatch_size=None,loss_weight_key=None):
    """Accumulate independent flight parts into one logical chunk update.

    Opt-in microbatching keeps T=128 recurrent credit assignment and the valid
    frame denominator of the full logical batch. It reduces simultaneous visual
    activations without changing optimizer/clip frequency or weighting parts.
    Frozen BN is required for independent flight microbatch equivalence.
    """
    if type(chunk_size) is not int or chunk_size<1 or not episodes:raise ValueError('Positive chunk and nonempty flights required')
    if microbatch_size is not None and (type(microbatch_size) is not int or microbatch_size<1):
        raise ValueError('Positive integer microbatch size required')
    lengths=[len(e['actions']) for e in episodes]
    if min(lengths)<1:raise ValueError('Empty flight')
    if training and opt is None:raise ValueError('Training requires optimizer')
    if microbatch_size is not None and any(isinstance(m,torch.nn.modules.batchnorm._BatchNorm) and m.training for m in model.modules()):
        raise ValueError('Microbatching requires frozen BatchNorm statistics')
    width=len(episodes) if microbatch_size is None else microbatch_size
    if loss_weight_key is not None:
        if not isinstance(loss_weight_key,str) or not loss_weight_key:raise ValueError('Loss weight key must be a nonempty string')
        for episode,n in zip(episodes,lengths):
            weights=episode.get(loss_weight_key)
            if (not isinstance(weights,torch.Tensor) or weights.shape!=(n,) or not weights.is_floating_point()
                or not torch.isfinite(weights).all().item() or not (weights>0).all().item()):
                raise ValueError('Per-frame loss weights must be positive finite floating vectors')
    hidden=model.initial_state(len(episodes));result=empty_totals()
    for offset in range(0,max(lengths),chunk_size):
        guard();steps=min(chunk_size,max(lengths)-offset)
        lengths_here=[max(0,min(steps,n-offset)) for n in lengths]
        valid_frames=sum(lengths_here);hidden_parts=[]
        denominator=float(valid_frames) if loss_weight_key is None else sum(
            float(episode[loss_weight_key][offset:offset+n].detach().cpu().double().sum())
            for episode,n in zip(episodes,lengths_here))
        if not math.isfinite(denominator) or denominator<=0:raise ValueError('Invalid valid-frame loss weight sum')
        if training:opt.zero_grad(set_to_none=True)
        for begin in range(0,len(episodes),width):
            guard();part=episodes[begin:begin+width];part_lengths=lengths_here[begin:begin+width]
            incoming=hidden[begin:begin+len(part)]
            if not any(part_lengths):
                hidden_parts.append(incoming);continue
            part_steps=steps if microbatch_size is None else max(part_lengths)
            tensors={}
            for key in ('images','state','maps','actions','ordinary','recovery','goal_capture'):
                example=part[0][key]
                target=torch.zeros((len(part),part_steps,*example.shape[1:]),dtype=example.dtype)
                for index,(episode,n) in enumerate(zip(part,part_lengths)):
                    if n:target[index,:n].copy_(episode[key][offset:offset+n])
                tensors[key]=target.to(device)
            tensors['maps']=tensors['maps'].float()
            loss_weights=None
            if loss_weight_key is not None:
                target_weights=torch.zeros((len(part),part_steps),dtype=torch.float32)
                for index,(episode,n) in enumerate(zip(part,part_lengths)):
                    if n:target_weights[index,:n].copy_(episode[loss_weight_key][offset:offset+n])
                loss_weights=target_weights.to(device)
            mask=torch.arange(part_steps,device=device)[None]<torch.tensor(part_lengths,device=device)[:,None]
            with torch.set_grad_enabled(training):
                prediction,candidate=model.sequence(tensors['images'],tensors['state'],tensors['maps'],hidden=incoming)
                errors=(prediction-tensors['actions']).square()
                numerator=errors*mask[:,:,None]
                if loss_weights is not None:numerator=numerator*loss_weights[:,:,None]
                loss=numerator.sum()/(denominator*3)
                if not torch.isfinite(loss):raise RuntimeError('Nonfinite recovery96 loss')
                if training:loss.backward()
                hidden_parts.append(candidate.detach())
            result['squared']+=(errors.detach()*mask[:,:,None]).sum((0,1)).cpu().numpy()
            result['frames']+=sum(part_lengths)
            for group in ('ordinary','recovery','goal_capture'):
                selected=tensors[group]&mask
                result[group+'_squared']+=(errors.detach()*selected[:,:,None]).sum((0,1)).cpu().numpy()
                result[group+'_frames']+=int(selected.sum().item())
            # Release graph/input references before the next visual forward.
            # Keep allocator reuse; no per-chunk synchronize/empty_cache calls.
            del prediction,candidate,errors,loss,numerator,tensors,mask,selected,target,loss_weights
            if loss_weight_key is not None:del target_weights
        if training:
            finite_gradients(model)
            torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
            opt.step();opt.zero_grad(set_to_none=True)
        hidden=torch.cat(hidden_parts,dim=0).detach()
        result['updates']+=int(training)
    return result


def optimizer_for(model):
    return torch.optim.AdamW([
        dict(params=list(model.backbone.parameters()),lr=1e-5),
        dict(params=[p for n,p in model.named_parameters() if not n.startswith('backbone.')],lr=1e-4)],
        weight_decay=1e-4)


def lr_factor(epoch, total_epochs=50):
    if total_epochs != 50 or not 1 <= epoch <= total_epochs:
        raise ValueError('Fixed 50 epoch schedule required')
    if epoch <= 2: return epoch/2
    return .1+.9*(1+math.cos(math.pi*(epoch-2)/(total_epochs-2)))/2


def set_epoch_lr(optimizer, epoch):
    factor=lr_factor(epoch)
    for group,base in zip(optimizer.param_groups,(1e-5,1e-4)): group['lr']=base*factor


def restore_checkpoint(saved, model, optimizer, identity, *, mps=True):
    if saved.get('identity')!=identity or saved.get('metadata',{}).get('model_contract')!=MODEL_CONTRACT:
        raise ValueError('Map96 resume identity/contract mismatch')
    epoch=saved.get('epoch')
    wall=saved.get('cumulative_wall_seconds',float('nan'))
    if type(epoch) is not int or not 1<=epoch<=50 or not math.isfinite(wall) or wall<0:
        raise ValueError('Invalid map96 checkpoint counters')
    if saved.get('schedule')!=dict(kind='two_epoch_warmup_cosine',total_epochs=50,last_epoch=epoch):
        raise ValueError('Map96 schedule state differs')
    model.load_state_dict(saved['model'],strict=True)
    optimizer.load_state_dict(saved['optimizer'])
    torch.set_rng_state(saved['torch_rng'])
    if mps: torch.mps.set_rng_state(saved['mps_rng'])
    random.setstate(saved['python_rng']);np.random.set_state(saved['numpy_rng'])


def checkpoint(model,optimizer,identity,epoch,wall,*,mps=True):
    saved=capture_checkpoint(model,optimizer,identity,epoch,wall,mps=mps)
    saved['schedule']=dict(kind='two_epoch_warmup_cosine',total_epochs=50,last_epoch=epoch)
    return saved


def resume_preflight(model, optimizer, episodes, path, identity, *, device='mps', chunk_size=128, guard=lambda:None,microbatch_size=None,loss_weight_key=None):
    """Serialize/restore a real unweighted update; restore all original learning state."""
    from .slam_training import assert_tree_close
    mps=device=='mps'
    original=capture_checkpoint(model,optimizer,identity,0,0.,mps=mps)
    mode=model.training
    probe=[{key:value[:min(16,len(episode['actions']))] if isinstance(value,torch.Tensor) else value for key,value in episode.items()} for episode in episodes]
    path=Path(path)
    if path.exists():raise ValueError('Preserve previous preflight artifact')
    def update():
        return train_batch(model,optimizer,probe,chunk_size=chunk_size,
            training=True,device=device,guard=guard,microbatch_size=microbatch_size,loss_weight_key=loss_weight_key)
    try:
        model.train();update()
        changed=[name for name,value in model.state_dict().items() if not torch.equal(original['model'][name],value.detach().cpu())]
        for prefix in ('backbone.','visual.','telemetry.','map_encoder.','memory.','control.'):
            if not any(name.startswith(prefix) for name in changed):raise RuntimeError('Preflight did not update '+prefix)
        torch.save(checkpoint(model,optimizer,identity,1,0.,mps=mps),path)
        expected_metrics=update()
        expected=checkpoint(model,optimizer,identity,1,0.,mps=mps)
        restore_checkpoint(torch.load(path,map_location='cpu',weights_only=False),model,optimizer,identity,mps=mps)
        observed_metrics=update();observed=checkpoint(model,optimizer,identity,1,0.,mps=mps)
        for key in ('model','optimizer','torch_rng','mps_rng','python_rng','numpy_rng'):
            assert_tree_close(expected[key],observed[key])
        for key in expected_metrics:
            np.testing.assert_allclose(expected_metrics[key],observed_metrics[key],rtol=1e-5,atol=1e-6)
        return dict(passed=True,changed_parameters=changed,frames=sum(len(e['actions']) for e in probe),
                    tolerance=dict(rtol=1e-5,atol=1e-6),file_roundtrip=True)
    finally:
        model.load_state_dict(original['model'],strict=True);optimizer.load_state_dict(original['optimizer'])
        torch.set_rng_state(original['torch_rng'])
        if mps:torch.mps.set_rng_state(original['mps_rng'])
        random.setstate(original['python_rng']);np.random.set_state(original['numpy_rng']);model.train(mode)
        path.unlink(missing_ok=True)


def manifest_records(path,split,seen,guard=lambda:None,*,expected_student_sha256=None):
    from .recovery96_collection import validate_manifest,source_identity
    path=Path(path)
    value=validate_manifest(path,split=split,require_complete=True,expected_source_hashes=source_identity(),expected_student_sha256=expected_student_sha256)
    if split not in ('train','validation') or value.get('split')!=split or value.get('contract')!=MODEL_CONTRACT:
        raise ValueError('Complete recovery training/validation contract required')
    root=path.parent.resolve();records=[];seeds=set()
    for row in value['episodes']:
        guard();seed=row['seed']
        if type(seed) is not int or seed in seen:raise ValueError('Recovery train/validation scene overlap')
        source=(root/row['directory']/'arrays.npz').resolve()
        if not source.is_relative_to(root) or digest(source)!=row['files']['arrays.npz']['sha256']:
            raise ValueError('Recovery source path/hash differs')
        records.append(dict(path=source,frames=row['n'],seed=seed,sha256=row['files']['arrays.npz']['sha256']))
        seeds.add(seed)
    seen.update(seeds);return records


def cache_plan(records,max_gib):
    # Includes all steady cached tensors: RGB, map, state/actions, three masks.
    frames=sum(row['frames'] for rows in records.values() for row in rows)
    expected=frames*(224*224*3+3*96*96+16*4+3)
    if not math.isfinite(max_gib) or max_gib<=0 or expected>max_gib*2**30:
        raise RuntimeError(f'Full ordered RAM cache requires {expected/2**30:.2f} GiB; exceeds configured budget')
    return dict(frames=frames,estimated_bytes=expected,max_bytes=int(max_gib*2**30),storage='RGB/maps uint8; full flights once')


def load_cache(root, records, guard=lambda:None):
    """Raw full flights loaded once per invocation; no compressed I/O per epoch."""
    from .recovery96_collection import validate_episode_arrays
    cache=[]
    metadata=json.loads((Path(root)/'manifest.json').read_text())
    rows={row['directory']:row for row in metadata['episodes']}
    for record in records:
        guard()
        if digest(record['path'])!=record['sha256']: raise ValueError('Dataset changed during cache load')
        with np.load(record['path'],allow_pickle=False) as archive:
            raw={k:archive[k].copy() for k in archive.files}
        validate_episode_arrays(raw)
        if len(raw['actions'])!=record['frames']: raise ValueError('Cached frame count differs')
        episode={out:torch.from_numpy(raw[key]) for out,key in
                 [('images','frames'),('state','state'),('maps','maps'),('actions','actions')]}
        episode['scenario']=rows[record['path'].parent.name]['scenario']
        episode['recovery']=torch.from_numpy(raw['recovery'])
        episode['ordinary']=~episode['recovery']
        episode['goal_capture']=torch.from_numpy(raw['goal_capture'])
        cache.append(episode)
    return cache


def summarize(totals):
    frames=totals['frames']
    result=dict(frames=frames,optimizer_steps=totals['updates'],mse=float(totals['squared'].sum()/(3*frames)),
        mse_per_action=(totals['squared']/frames).tolist(),rmse_per_action=np.sqrt(totals['squared']/frames).tolist())
    for group in ('ordinary','recovery','goal_capture'):
        n=totals[group+'_frames'];squared=totals[group+'_squared']
        result[group+'_frames']=n;result[group+'_mse']=float(squared.sum()/(n*3)) if n else None
        result[group+'_mse_per_action']=(squared/n).tolist() if n else None
    return result


def wall_watermark(*values):
    if any(not isinstance(value,(int,float)) or not math.isfinite(value) or value<0 for value in values):
        raise ValueError('Invalid cumulative wall watermark')
    return max(values,default=0.)


def require_resume_evaluation(output,epoch,checksum,identity):
    """A saved training epoch does not imply its required flight eval finished."""
    if identity.get('evaluation_every') is None or epoch%identity['evaluation_every']:
        return
    from .recovery96_evaluation import summary
    path=Path(output)/f'evaluation-{epoch:03d}.json'
    if not path.exists():raise RuntimeError('Required full development evaluation is missing; complete it before resuming training')
    result=json.loads(path.read_text())
    if (result.get('epoch')!=epoch or result.get('checkpoint_sha256')!=checksum
        or result.get('suite')!='full' or result.get('sensor_profile')!='low-drift' or result.get('role')!='child'
        or result.get('source_hashes')!=identity['dataset_source_hashes']
        or result.get('evaluation_source_sha256')!=identity['source_sha256']['recovery96_evaluation.py']
        or not summary(result)['selectable']):
        raise RuntimeError('Required full development evaluation is invalid or incomplete; refusing blind resume')


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('data','output','nas','initial-policy'):p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--initial-policy-sha256',required=True)
    p.add_argument('--batch-size',type=int,default=2);p.add_argument('--chunk-size',type=int,default=128)
    p.add_argument('--epochs',type=int,default=50);p.add_argument('--total-epochs',type=int,default=50)
    p.add_argument('--wall-seconds',type=float,default=28800.);p.add_argument('--resume',type=Path)
    p.add_argument('--seed',type=int,default=20261109)
    p.add_argument('--ram-cache-max-gib',type=float,default=24.)
    p.add_argument('--skip-evaluation',action='store_true',help='Preflight/benchmark only; production evaluates every five epochs')
    p.add_argument('--eval-every',type=int,default=5)
    args=p.parse_args(argv)
    if (args.eval_every!=5 or args.total_epochs!=50 or not 1<=args.epochs<=50 or args.batch_size<1 or args.chunk_size<1
            or not math.isfinite(args.wall_seconds) or not 1<=args.wall_seconds<=28800):
        raise ValueError('Requires bounded <=50 epochs, <=8 hours and positive batch/chunk sizes')
    strict_mps();torch.mps.set_per_process_memory_fraction(.35);args.nas=verified_nas_path(args.nas)
    if args.output.resolve().is_relative_to(Path('/Volumes')): raise ValueError('Active training must be local')
    args.output.mkdir(parents=True,exist_ok=True)
    if not args.resume and any(args.output.iterdir()): raise ValueError('Fresh run requires empty output')
    lock=args.output/'run.lock';fd=os.open(lock,os.O_CREAT|os.O_EXCL|os.O_WRONLY)
    os.write(fd,str(os.getpid()).encode());os.close(fd)
    prior_status=json.loads((args.output/'status.json').read_text()) if args.resume and (args.output/'status.json').exists() else {}
    started=time.monotonic();before=swapouts();cumulative=wall_watermark(prior_status.get('cumulative_wall_seconds',0.));epoch_done=0
    last_status=0.;identity_sha256=None
    def elapsed():return cumulative+time.monotonic()-started
    def guard():
        if elapsed()>=args.wall_seconds: raise RuntimeError('Cumulative map96 8 hour wall budget reached')
        if swapouts()>before: raise RuntimeError('New swapouts; stopping map96 trainer')
    def status(**values):
        nonlocal last_status
        now=time.monotonic()
        if values.get('stage') in ('train','validation') and now-last_status<5: return
        last_status=now
        atomic_json(args.output/'status.json',dict(trainer_contract=TRAINER_CONTRACT,model_contract=MODEL_CONTRACT,
            simulator_only=True,device='mps',run_id=args.output.name,epochs=args.epochs,
            identity_sha256=identity_sha256,last_complete_epoch=epoch_done,cumulative_wall_seconds=elapsed(),**values))
    try:
        status(stage='preparing')
        torch.set_num_threads(4);torch.manual_seed(args.seed);np.random.seed(args.seed);random.seed(args.seed)
        seen=set();records={};cache={};manifests={}
        for split in ('train','validation'):
            manifest=args.data/split/'manifest.json';manifests[split]=digest(manifest)
            records[split]=manifest_records(manifest,split,seen,guard,expected_student_sha256=args.initial_policy_sha256)
        ram_plan=cache_plan(records,args.ram_cache_max_gib)
        atomic_json(args.output/'ram-plan.json',ram_plan)
        for split in ('train','validation'):cache[split]=load_cache(args.data/split,records[split],guard)
        initial_hash=digest(args.initial_policy)
        if initial_hash!=args.initial_policy_sha256: raise ValueError('Registered map96 parent checkpoint hash differs')
        from .recovery96_collection import source_identity
        identity=dict(source_commit=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),map_mode='visible',dataset_source_hashes=source_identity(),evaluation_every=None if args.skip_evaluation else 5,evaluation_suite='full60',sensor_profile='low-drift',trainer_contract=TRAINER_CONTRACT,model_contract=MODEL_CONTRACT,manifests=manifests,
            source_sha256={name:digest(Path(__file__).with_name(name)) for name in SOURCE_FILES},
            parent_checkpoint_sha256=initial_hash,batch_size=args.batch_size,chunk_size=args.chunk_size,
            seed=args.seed,total_epochs=50,
            recipe=dict(vision_lr=1e-5,head_lr=1e-4,weight_decay=1e-4,clip_norm=1.,
                warmup_epochs=2,cosine_final_factor=.1,loss='unweighted_per_valid_frame_mse; scenario_balanced_whole_flights',
                diagnostics='ordinary=not recovery; recovery/goal_capture causal collection masks',
                continuation='new task/data; parent model weights only; fresh optimizer/RNG/schedule',
                recurrent='whole-flight ordered; detached between chunks; tail mask',map_mode='visible'))
        model=RecoveryPolicy()
        parent=torch.load(args.initial_policy,map_location='cpu',weights_only=False)
        if parent.get('trained') is not True or type(parent.get('epoch')) is not int or parent['epoch']<1:
            raise ValueError('Weight-only parent must be a trained completed map96 epoch')
        identity['initialization']=load_map96_warmstart(model,parent)
        del parent
        if not all(p.requires_grad for p in model.parameters()): raise RuntimeError('All weights must be trainable')
        identity_sha256=hashlib.sha256(json.dumps(identity,sort_keys=True,separators=(',',':')).encode()).hexdigest()
        model.to('mps');optimizer=optimizer_for(model)
        if args.resume:
            if prior_status.get('identity_sha256') not in (None,identity_sha256):raise ValueError('Prior runtime identity differs')
            latest=sorted(args.output.glob('epoch-*.pt'))
            if not latest or args.resume.resolve()!=latest[-1].resolve(): raise ValueError('Resume must use exact latest epoch checkpoint')
            receipt=json.loads(args.resume.with_suffix('.json').read_text())
            if digest(args.resume)!=receipt['checkpoint_sha256']: raise ValueError('Resume checkpoint hash differs')
            saved=torch.load(args.resume,map_location='cpu',weights_only=False)
            restore_checkpoint(saved,model,optimizer,identity)
            epoch_done=saved['epoch'];cumulative=wall_watermark(cumulative,saved['cumulative_wall_seconds'],receipt['cumulative_wall_seconds']);del saved
            require_resume_evaluation(args.output,epoch_done,receipt['checkpoint_sha256'],identity)
        atomic_json(args.output/'identity.json',identity)
        mirror_file(args.output/'identity.json',args.nas)
        guard()
        preflight=resume_preflight(model,optimizer,cache['train'][:args.batch_size],args.output/'resume-preflight.pt',identity,
            chunk_size=args.chunk_size,guard=guard)
        preflight_path=args.output/('preflight.json' if not args.resume else f'preflight-resume-{epoch_done:03d}-{time.time_ns()}.json')
        atomic_json(preflight_path,preflight)
        mirror_file(preflight_path,args.nas)
        def evaluation_progress(value):
            guard();status(stage='evaluation',epoch=epoch_done,evaluation_progress=value)
        if not args.resume:
            model.eval();totals=empty_totals()
            initial_order=length_bucket_order(cache['validation'],args.batch_size)
            for offset in range(0,len(cache['validation']),args.batch_size):
                value=train_batch(model,None,initial_order[offset:offset+args.batch_size],
                    chunk_size=args.chunk_size,training=False,guard=guard)
                for key in totals:totals[key]+=value[key]
            initial_metrics=summarize(totals)
            atomic_json(args.output/'initial-validation.json',dict(parent_checkpoint_sha256=initial_hash,metrics=initial_metrics))
            mirror_file(args.output/'initial-validation.json',args.nas)
            if not args.skip_evaluation:
                status(stage='evaluation',epoch=0)
                initial_path=args.output/'initial-evaluation.json'
                initial_result=evaluation_preserving_rng(model,initial_path,initial_hash,0,min(1800.,args.wall_seconds-elapsed()),progress=evaluation_progress,source_checkpoint_epoch=identity['initialization']['parent_epoch'])
                atomic_json(initial_path.with_suffix('.summary.json'),initial_result)
                mirror_file(initial_path,args.nas);mirror_file(initial_path.with_suffix('.summary.json'),args.nas)
                if not initial_result['selectable']:raise RuntimeError('Parent initialization evaluation incomplete or invalid')
                guard();status(stage='initial-validation-complete',epoch=0)
        for epoch in range(epoch_done+1,args.epochs+1):
            guard();set_epoch_lr(optimizer,epoch);metrics={}
            for split in ('train','validation'):
                training=split=='train';model.train(training);order=list(cache[split])
                if training: order=balanced_order(order,args.seed+epoch)
                order=length_bucket_order(order,args.batch_size,args.seed+epoch if training else None)
                totals=empty_totals()
                split_started=time.monotonic()
                for offset in range(0,len(order),args.batch_size):
                    value=train_batch(model,optimizer,order[offset:offset+args.batch_size],
                        chunk_size=args.chunk_size,training=training,guard=guard)
                    for key in totals:totals[key]+=value[key]
                    status(stage=split,epoch=epoch,episodes_done=min(offset+args.batch_size,len(order)),episodes_total=len(order),
                        frames=totals['frames'],samples_per_second=totals['frames']/max(time.monotonic()-split_started,1e-9),
                        allocated_bytes=torch.mps.current_allocated_memory(),driver_bytes=torch.mps.driver_allocated_memory())
                metrics[split]=summarize(totals)
            guard();destination=args.output/f'epoch-{epoch:03d}.pt'
            if destination.exists(): raise RuntimeError('Preserve existing completed epoch')
            temp=destination.with_suffix('.tmp');torch.save(checkpoint(model,optimizer,identity,epoch,elapsed()),temp);temp.replace(destination)
            sha=mirror_file(destination,args.nas)
            receipt=dict(epoch=epoch,metrics=metrics,checkpoint_sha256=sha,nas_verified=True,
                         cumulative_wall_seconds=elapsed(),new_swapouts=swapouts()-before)
            atomic_json(destination.with_suffix('.json'),receipt);mirror_file(destination.with_suffix('.json'),args.nas)
            epoch_done=epoch
            latest=dict(epoch=epoch,checkpoint_sha256=sha,path=str(destination))
            atomic_json(args.output/'latest.json',latest)
            best_validation=args.output/'best-validation.json'
            if not best_validation.exists() or metrics['validation']['mse']<json.loads(best_validation.read_text())['mse']:
                atomic_json(best_validation,dict(**latest,mse=metrics['validation']['mse']))
            print(json.dumps(receipt,allow_nan=False),flush=True)
            if not args.skip_evaluation and (epoch%5==0 or epoch==args.epochs):
                guard();status(stage='evaluation',epoch=epoch,latest_checkpoint=latest)
                evaluation_path=args.output/f'evaluation-{epoch:03d}.json'
                result=evaluation_preserving_rng(model,evaluation_path,sha,epoch,min(1800.,args.wall_seconds-elapsed()),progress=evaluation_progress)
                guard()
                atomic_json(evaluation_path.with_suffix('.summary.json'),result)
                mirror_file(evaluation_path,args.nas);mirror_file(evaluation_path.with_suffix('.summary.json'),args.nas)
                if not result['selectable']:
                    raise RuntimeError('Development evaluation is incomplete or invalid; refusing to continue training without a selectable flight result')
                if result['selectable']:
                    best_path=args.output/'best-flight.json'
                    candidate=dict(**latest,score=result['score'],collisions=result['counts'].get('collision',0),
                        summary=result,evaluation_path=str(evaluation_path))
                    old=json.loads(best_path.read_text()) if best_path.exists() else None
                    if old is None or (candidate['score'],-candidate['collisions'])>(old['score'],-old['collisions']):
                        atomic_json(best_path,candidate)
                status(stage='epoch-complete',epoch=epoch,latest_checkpoint=latest)

        status(stage='complete')
    except Exception as exc:
        status(stage='stopped',reason=str(exc));raise
    finally:lock.unlink(missing_ok=True)

if __name__=='__main__':main()
