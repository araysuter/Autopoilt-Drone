"""Bounded strict-MPS, whole-flight batched map96 imitation training."""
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
from .slam96_model import MODEL_CONTRACT, SlamVelocityPolicy
from .slam96_data import manifest_records
from .levit_training import atomic_json, digest, swapouts
from .velocity_training import (strict_mps, capture_checkpoint,
    load_initial_backbone, verified_nas_path, mirror_file)

TRAINER_CONTRACT = 'slam96-batched-fullflight-balanced-tbptt-warmcos50-v1'
SOURCE_FILES = ('slam96_training.py','slam96_data.py','slam96_model.py','slam_model.py',
                'velocity_training.py','velocity_model.py','levit_training.py','slam96_evaluation.py')


def finite_gradients(model):
    gradients=[(name,p.grad) for name,p in model.named_parameters() if p.requires_grad]
    missing=[name for name,grad in gradients if grad is None]
    if missing: raise RuntimeError(f'Trainable parameters without gradients: {missing}')
    if not torch.stack([torch.isfinite(grad).all() for _,grad in gradients]).all().item():
        raise RuntimeError('Nonfinite map96 gradients')


def evaluation_preserving_rng(model, output, checksum, epoch, wall_seconds):
    from .slam96_evaluation import evaluate_model, summary
    state=(random.getstate(),np.random.get_state(),torch.get_rng_state(),torch.mps.get_rng_state())
    mode=model.training
    try:
        return summary(evaluate_model(model,output,checksum,epoch,wall_seconds=wall_seconds))
    finally:
        random.setstate(state[0]);np.random.set_state(state[1]);torch.set_rng_state(state[2]);torch.mps.set_rng_state(state[3])
        model.train(mode)


def critical_mask(actions, disturbance=False):
    """Target-derived diagnostics; these labels never enter the student inputs."""
    critical = (actions[:,1].abs() > .2) | (actions[:,2].abs() > .2) | (actions[:,0] < .5)
    if disturbance:
        stamps = torch.arange(len(actions),device=actions.device,dtype=torch.float64)/20
        critical |= (stamps-2.).abs() <= 2.
    return critical


def critical_probability(episodes):
    total = sum(len(e['actions']) for e in episodes)
    count = sum(int(e['critical'].sum()) for e in episodes)
    p = count/total if total else float('nan')
    if not math.isfinite(p) or not 0 < p < 1:
        raise ValueError('Balanced loss requires nonempty critical and ordinary training groups')
    return p


def balance_weights(critical, p):
    if not math.isfinite(p) or not 0 < p < 1:
        raise ValueError('Critical probability must be finite and strictly between zero and one')
    return torch.where(critical, .5/p, .5/(1-p))


def train_batch(model, opt, episodes, *, chunk_size=128, critical_probability,
                training, device='mps', guard=lambda:None, map_dtype=torch.float32):
    """Chronological TBPTT on independent flights; padded tails carry no loss.

    ``critical`` is a bool target mask, never forwarded to the model. CPU images
    and maps stay uint8; only the current chunk maps become floating on device.
    """
    if type(chunk_size) is not int or chunk_size < 1 or not episodes:
        raise ValueError('Nonempty flights and positive integer chunk size required')
    lengths = [len(e['actions']) for e in episodes]
    if min(lengths) < 1: raise ValueError('Empty flight')
    if training and opt is None: raise ValueError('Training requires optimizer')
    balance_weights(torch.tensor([True]),critical_probability)
    hidden = model.initial_state(len(episodes))
    result = dict(squared=np.zeros(3),critical_squared=np.zeros(3),frames=0,
                  critical_frames=0,weighted_sum=0.,updates=0)
    for offset in range(0,max(lengths),chunk_size):
        guard()
        steps = min(chunk_size,max(lengths)-offset)
        lengths_here = [max(0,min(steps,n-offset)) for n in lengths]
        tensors = {}
        for key in ('images','state','maps','actions','critical'):
            example = episodes[0][key]
            target = torch.zeros((len(episodes),steps,*example.shape[1:]),dtype=example.dtype)
            for index,(episode,n) in enumerate(zip(episodes,lengths_here)):
                if n: target[index,:n].copy_(episode[key][offset:offset+n])
            tensors[key] = target.to(device)
        tensors['maps'] = tensors['maps'].to(dtype=map_dtype)
        mask = torch.arange(steps,device=device)[None] < torch.tensor(lengths_here,device=device)[:,None]
        critical = tensors.pop('critical') & mask
        weights = balance_weights(critical,critical_probability) if training else torch.ones_like(mask,dtype=torch.float32)
        with torch.set_grad_enabled(training):
            prediction,candidate = model.sequence(tensors['images'],tensors['state'],tensors['maps'],hidden=hidden)
            errors = (prediction-tensors['actions']).square()
            # Divide by actual valid frames, never by padded size or local weight
            # sum: weights have mean one over the full training distribution.
            loss = (errors*weights[:,:,None]*mask[:,:,None]).sum()/(mask.sum()*3)
            if not torch.isfinite(loss): raise RuntimeError('Nonfinite map96 loss')
            if training:
                opt.zero_grad(set_to_none=True)
                loss.backward()
                finite_gradients(model)
                torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
                opt.step()
                opt.zero_grad(set_to_none=True)
            hidden = candidate.detach()
        result['squared'] += (errors.detach()*mask[:,:,None]).sum((0,1)).cpu().numpy()
        result['critical_squared'] += (errors.detach()*critical[:,:,None]).sum((0,1)).cpu().numpy()
        result['frames'] += sum(lengths_here)
        result['critical_frames'] += int(critical.sum().item())
        result['weighted_sum'] += float((errors.detach()*weights[:,:,None]*mask[:,:,None]).sum().item())
        result['updates'] += int(training)
    return result


def optimizer_for(model):
    return torch.optim.AdamW([
        dict(params=list(model.backbone.parameters()),lr=3e-5),
        dict(params=[p for n,p in model.named_parameters() if not n.startswith('backbone.')],lr=3e-4)],
        weight_decay=1e-4)


def lr_factor(epoch, total_epochs=50):
    if total_epochs not in (50, 150) or type(epoch) is not int or not 1 <= epoch <= total_epochs:
        raise ValueError('Epoch outside the registered 50- or 150-epoch schedule')
    if epoch <= 2: return epoch/2
    return .1+.9*(1+math.cos(math.pi*(epoch-2)/(total_epochs-2)))/2


def set_epoch_lr(optimizer, epoch, total_epochs=50):
    factor=lr_factor(epoch, total_epochs)
    for group,base in zip(optimizer.param_groups,(3e-5,3e-4)): group['lr']=base*factor


def restore_checkpoint(saved, model, optimizer, identity, *, mps=True):
    if saved.get('identity')!=identity or saved.get('metadata',{}).get('model_contract')!=model.metadata()['model_contract']:
        raise ValueError('Map96 resume identity/contract mismatch')
    epoch=saved.get('epoch')
    wall=saved.get('cumulative_wall_seconds',float('nan'))
    total_epochs = identity.get('total_epochs', 50)
    if total_epochs not in (50, 150) or type(epoch) is not int or not 1<=epoch<=total_epochs or not math.isfinite(wall) or wall<0:
        raise ValueError('Invalid map96 checkpoint counters')
    if saved.get('schedule')!=dict(kind='two_epoch_warmup_cosine',total_epochs=total_epochs,last_epoch=epoch):
        raise ValueError('Map96 schedule state differs')
    model.load_state_dict(saved['model'],strict=True)
    optimizer.load_state_dict(saved['optimizer'])
    torch.set_rng_state(saved['torch_rng'])
    if mps: torch.mps.set_rng_state(saved['mps_rng'])
    random.setstate(saved['python_rng']);np.random.set_state(saved['numpy_rng'])


def checkpoint(model,optimizer,identity,epoch,wall,*,mps=True):
    total_epochs = identity.get('total_epochs', 50)
    lr_factor(epoch, total_epochs)
    saved=capture_checkpoint(model,optimizer,identity,epoch,wall,mps=mps)
    saved['schedule']=dict(kind='two_epoch_warmup_cosine',total_epochs=total_epochs,last_epoch=epoch)
    return saved


def resume_preflight(model, optimizer, episodes, path, identity, *, critical_probability,
                     device='mps', chunk_size=128, guard=lambda:None, map_dtype=torch.float32):
    """Serialize/restore a real balanced update; restore all original learning state."""
    from .slam_training import assert_tree_close
    mps=device=='mps'
    original=capture_checkpoint(model,optimizer,identity,0,0.,mps=mps)
    mode=model.training
    probe=[{key:value[:min(16,len(episode['actions']))] for key,value in episode.items()} for episode in episodes]
    path=Path(path)
    if path.exists():raise ValueError('Preserve previous preflight artifact')
    def update():
        return train_batch(model,optimizer,probe,chunk_size=chunk_size,
            critical_probability=critical_probability,training=True,device=device,guard=guard,map_dtype=map_dtype)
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


def load_cache(root, records, guard=lambda:None):
    """Raw full flights loaded once per invocation; no compressed I/O per epoch."""
    from .slam96_collection import validate_episode_arrays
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
        episode['critical']=critical_mask(episode['actions'],rows[record['path'].parent.name]['disturbance']!='baseline')
        cache.append(episode)
    return cache


def summarize(totals):
    frames=totals['frames'];critical=totals['critical_frames']
    return dict(frames=frames,optimizer_steps=totals['updates'],
        mse=float(totals['squared'].sum()/(3*frames)),
        rmse_per_action=np.sqrt(totals['squared']/frames).tolist(),
        mse_per_action=(totals['squared']/frames).tolist(),
        weighted_mse=totals['weighted_sum']/(3*frames),critical_frames=critical,
        critical_mse=float(totals['critical_squared'].sum()/(3*critical)) if critical else None,
        critical_mse_per_action=(totals['critical_squared']/critical).tolist() if critical else None)


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('data','output','nas','initial-backbone'):p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--initial-backbone-sha256',required=True)
    p.add_argument('--batch-size',type=int,default=4);p.add_argument('--chunk-size',type=int,default=128)
    p.add_argument('--epochs',type=int,default=50);p.add_argument('--total-epochs',type=int,default=50)
    p.add_argument('--wall-seconds',type=float,default=28800.);p.add_argument('--resume',type=Path)
    p.add_argument('--seed',type=int,default=20261109)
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
    started=time.monotonic();before=swapouts();cumulative=0.;epoch_done=0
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
            records[split]=manifest_records(manifest,split,seen,guard)
            cache[split]=load_cache(args.data/split,records[split],guard)
        probability=critical_probability(cache['train'])
        initial_hash=digest(args.initial_backbone)
        if initial_hash!=args.initial_backbone_sha256: raise ValueError('Initial backbone hash differs')
        from .slam96_collection import source_identity
        identity=dict(source_commit=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),map_mode='visible',dataset_source_hashes=source_identity(),evaluation_every=None if args.skip_evaluation else 5,trainer_contract=TRAINER_CONTRACT,model_contract=MODEL_CONTRACT,manifests=manifests,
            source_sha256={name:digest(Path(__file__).with_name(name)) for name in SOURCE_FILES},
            initial_backbone_sha256=initial_hash,batch_size=args.batch_size,chunk_size=args.chunk_size,
            critical_probability=probability,seed=args.seed,total_epochs=50,
            recipe=dict(vision_lr=3e-5,head_lr=3e-4,weight_decay=1e-4,clip_norm=1.,
                warmup_epochs=2,cosine_final_factor=.1,loss='equal_mass_critical_ordinary_training_only',
                critical='abs(lateral)>.2 or abs(yaw)>.2 or forward<.5 or disturbance within2s',
                recurrent='whole-flight ordered; detached between chunks; tail mask',map_mode='visible'))
        model=SlamVelocityPolicy()
        identity['initialization']=load_initial_backbone(model,torch.load(args.initial_backbone,map_location='cpu',weights_only=False))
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
            epoch_done=saved['epoch'];cumulative=max(saved['cumulative_wall_seconds'],receipt['cumulative_wall_seconds'],prior_status.get('cumulative_wall_seconds',0.));del saved
        atomic_json(args.output/'identity.json',identity)
        mirror_file(args.output/'identity.json',args.nas)
        guard()
        preflight=resume_preflight(model,optimizer,cache['train'][:args.batch_size],args.output/'resume-preflight.pt',identity,
            critical_probability=probability,chunk_size=args.chunk_size,guard=guard)
        atomic_json(args.output/'preflight.json',preflight)
        mirror_file(args.output/'preflight.json',args.nas)
        for epoch in range(epoch_done+1,args.epochs+1):
            guard();set_epoch_lr(optimizer,epoch);metrics={}
            for split in ('train','validation'):
                training=split=='train';model.train(training);order=list(cache[split])
                if training: random.Random(args.seed+epoch).shuffle(order)
                totals=dict(squared=np.zeros(3),critical_squared=np.zeros(3),frames=0,critical_frames=0,weighted_sum=0.,updates=0)
                split_started=time.monotonic()
                for offset in range(0,len(order),args.batch_size):
                    value=train_batch(model,optimizer,order[offset:offset+args.batch_size],
                        chunk_size=args.chunk_size,critical_probability=probability,training=training,guard=guard)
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
                         cumulative_wall_seconds=elapsed(),critical_probability=probability,new_swapouts=swapouts()-before)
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
                result=evaluation_preserving_rng(model,evaluation_path,sha,epoch,min(1200.,args.wall_seconds-elapsed()))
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
