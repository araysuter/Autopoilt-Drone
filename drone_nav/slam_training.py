"""Paired simulator SLAM-map experiment: raw RGB, full-flight TBPTT, strict MPS."""
from __future__ import annotations
import argparse
import copy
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
from .slam_model import SlamVelocityPolicy, MODEL_CONTRACT
from .velocity_training import (strict_mps, cpu_tree, capture_checkpoint, optimizer_for,
    finite_gradients, release_cache, verified_nas_path, mirror_file, load_initial_backbone)
from .levit_training import atomic_json, digest, swapouts

TRAINER_CONTRACT = 'slam-raw-rgb-map-paired-tbptt128-v1'
EXTENSION_CONTRACT = 'slam-raw-rgb-map-paired-tbptt128-extension75-v2'
PARENT_SOURCE_COMMIT = 'b32c82574e149b20c9329abb93a8bdcc0e35da9c'
PARENT_TRAINER_SHA256 = 'f9fd0c8f3912d55d14ea351a747b06f6b32f9469cabb2abe456ea2d5bd9db4fe'
CHUNK_SIZE = 128
MAP_MODES = ('visible', 'zero')


def validate_budget(epochs, wall_seconds, *, extension=False):
    low,high = (26,75) if extension else (1,25)
    if type(epochs) is not int or not low <= epochs <= high:
        raise ValueError(f'SLAM experiment permits {low} to {high} total epochs per arm')
    if not math.isfinite(wall_seconds) or not 1 <= wall_seconds <= 10800:
        raise ValueError('SLAM arm permits at most 10800 cumulative wall seconds')


def load_episode(path):
    with np.load(path, allow_pickle=False) as arrays:
        required={'frames','state','maps','actions','timestamps','next_timestamps'}
        if not required.issubset(arrays.files): raise ValueError('SLAM episode arrays missing')
        if {'previous_actions','previous_action','global_state','global_position','obstacles'} & set(arrays.files):
            raise ValueError('Privileged/global or action-history inputs are forbidden')
        raw={key:arrays[key].copy() for key in required}
    n=len(raw['actions'])
    if not 1<=n<=1200 or raw['frames'].dtype!=np.uint8 or raw['frames'].shape!=(n,224,224,3):
        raise ValueError('Expected nonempty uint8 RGB224 flight')
    for key,tail in [('state',(13,)),('maps',(3,32,32)),('actions',(3,)),('timestamps',()),('next_timestamps',())]:
        a=raw[key]
        if a.shape!=(n,*tail) or not np.issubdtype(a.dtype,np.floating) or not np.isfinite(a).all():
            raise ValueError(f'Invalid SLAM episode {key}')
    if np.abs(raw['actions']).max()>1.000001: raise ValueError('Actions must be normalized')
    if not np.all((raw['maps']==0.) | (raw['maps']==1.)):
        raise ValueError('SLAM occupied/free/visited maps must be binary')
    if np.any(raw['maps'][:,0]*raw['maps'][:,1]):
        raise ValueError('SLAM occupied and observed-free cells conflict')
    stamps,following=raw['timestamps'],raw['next_timestamps']
    if (not np.allclose(stamps,np.arange(n)/20,atol=1e-8,rtol=0)
            or not np.allclose(following-stamps,.05,atol=1e-8,rtol=0)
            or not np.allclose(following[:-1],stamps[1:],atol=1e-8,rtol=0)):
        raise ValueError('SLAM camera/state/map/action timestamp causality differs')
    return {out:torch.from_numpy(raw[key]) for out,key in
            [('images','frames'),('state','state'),('maps','maps'),('actions','actions')]}


def manifest_records(path, split, seen, guard=lambda:None):
    if split not in ('train','validation'):raise ValueError('SLAM training forbids development datasets')
    from .slam_experiment import plan, source_identity
    path=Path(path)
    if path.is_dir():path/='manifest.json'
    value=json.loads(path.read_text());registered=plan(split);expected_sources=source_identity()
    if (value.get('contract')!=MODEL_CONTRACT or value.get('split')!=split
            or value.get('status')!='complete' or value.get('eligible_for_training') is not True
            or value.get('registered_plan')!=registered or len(registered)!=16
            or len(value.get('episodes',[]))!=16):
        raise ValueError('Requires all 16 qualified registered SLAM flights per split')
    if value.get('source_hashes')!=expected_sources:
        raise ValueError('SLAM dataset source identity differs from pinned source')
    root=path.parent.resolve();records=[];directories=set()
    for name,sha in expected_sources.items():
        if Path(name).name!=name or digest(root/'source-snapshot'/name)!=sha:
            raise ValueError('SLAM dataset source snapshot differs')
    for record,case in zip(value['episodes'],registered):
        guard()
        if any(record.get(key)!=item for key,item in case.items()):
            raise ValueError('SLAM episode differs from registered layout/perturbation')
        if record.get('eligible_for_training') is not True:
            raise ValueError('SLAM episode is ineligible')
        outcome=record.get('outcome',{})
        if (outcome.get('success') is not True or outcome.get('collision') or outcome.get('out_of_bounds')
                or record.get('error') or (case.get('disturbance')!='baseline'
                                         and record.get('disturbance_applied') is not True)):
            raise ValueError('SLAM expert flight was not safely qualified')
        if type(record.get('n')) is not int or not 1<=record['n']<=1200:
            raise ValueError('Invalid registered frame count')
        directory=record.get('directory')
        if not isinstance(directory,str) or directory!=case['episode_id'] or directory in directories:
            raise ValueError('Duplicate SLAM flight directory')
        directories.add(directory)
        seed=record['seed']
        if type(seed) is not int or seed in seen:
            raise ValueError('SLAM train/validation scene overlap')
        source=(root/directory/'arrays.npz').resolve()
        if not source.is_relative_to(root) or digest(source)!=record['files']['arrays.npz']['sha256']:
            raise ValueError('SLAM episode path/hash differs')
        if json.loads((source.parent/'episode.json').read_text())!=record:
            raise ValueError('SLAM episode metadata differs from manifest')
        data=load_episode(source)
        if len(data['actions'])!=record['n']:raise ValueError('SLAM recorded frame count differs')
        records.append(dict(path=source,frames=record['n'],seed=seed,
                            sha256=record['files']['arrays.npz']['sha256']))
        del data
    # Baseline and disturbed trajectories intentionally share one scene seed.
    seeds={r['seed'] for r in records}
    if len(seeds)!=8:raise ValueError('SLAM curriculum must contain eight scene groups')
    seen.update(seeds)
    return records


def run_episode(model, optimizer, data, *, training, map_mode, guard=lambda:None,
                device='mps', chunk_size=CHUNK_SIZE):
    if map_mode not in MAP_MODES:raise ValueError('Unknown map ablation mode')
    hidden=model.initial_state(1);squared=np.zeros(3,dtype=np.float64);frames=updates=0
    for offset in range(0,len(data['actions']),chunk_size):
        guard()
        batch={k:v[offset:offset+chunk_size].to(device) for k,v in data.items()}
        maps=batch['maps'] if map_mode=='visible' else torch.zeros_like(batch['maps'])
        with torch.set_grad_enabled(training):
            prediction,candidate=model.sequence(batch['images'][None],batch['state'][None],maps[None],hidden=hidden)
            errors=(prediction[0]-batch['actions']).square();loss=errors.mean()
            if not torch.isfinite(loss):raise RuntimeError('Nonfinite SLAM loss')
            if training:
                optimizer.zero_grad(set_to_none=True);loss.backward();finite_gradients(model)
                torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
                optimizer.step();optimizer.zero_grad(set_to_none=True)
            hidden=candidate.detach()
        squared+=errors.detach().sum(0).cpu().numpy();frames+=len(errors);updates+=int(training)
        del batch,maps,prediction,candidate,errors,loss
    return squared,frames,updates


def restore_checkpoint(saved, model, optimizer, identity, *, mps=True):
    if saved.get('identity')!=identity or saved.get('metadata',{}).get('model_contract')!=MODEL_CONTRACT:
        raise ValueError('SLAM resume identity/contract mismatch')
    maximum=75 if identity.get('trainer_contract')==EXTENSION_CONTRACT else 25
    if type(saved.get('epoch')) is not int or not 0<=saved['epoch']<=maximum:
        raise ValueError('Invalid saved SLAM epoch')
    if not math.isfinite(saved.get('cumulative_wall_seconds',float('nan'))) or saved['cumulative_wall_seconds']<0:
        raise ValueError('Invalid saved SLAM wall counter')
    model.load_state_dict(saved['model'],strict=True);optimizer.load_state_dict(saved['optimizer'])
    torch.set_rng_state(saved['torch_rng'])
    if mps:torch.mps.set_rng_state(saved['mps_rng'])
    random.setstate(saved['python_rng']);np.random.set_state(saved['numpy_rng'])


def extend_checkpoint(saved, identity, parent_sha256):
    """Allow only the reviewed epoch25 budget migration; retain all learning state.

    The caller verifies the parent file SHA before deserialization. Dataset,
    model, initialization, hyperparameters and helper sources must match exactly.
    Only this trainer's source/version and the enclosing commit may change.
    """
    old=saved.get('identity',{})
    if (saved.get('trained') is not True or saved.get('epoch')!=25
            or saved.get('metadata',{}).get('model_contract')!=MODEL_CONTRACT
            or old.get('trainer_contract')!=TRAINER_CONTRACT
            or old.get('source_commit')!=PARENT_SOURCE_COMMIT
            or old.get('source_sha256',{}).get('slam_training.py')!=PARENT_TRAINER_SHA256
            or identity.get('trainer_contract')!=EXTENSION_CONTRACT):
        raise ValueError('Only the registered completed epoch25 parent may extend')
    lineage=identity.get('extension',{})
    if (lineage.get('parent_sha256')!=parent_sha256 or lineage.get('parent_identity')!=old
            or lineage.get('parent_epoch')!=25 or lineage.get('maximum_epoch')!=75):
        raise ValueError('Extension lineage mismatch')
    before,after=copy.deepcopy(old),copy.deepcopy(identity)
    after.pop('extension')
    for value in (before,after):
        value.pop('trainer_contract');value.pop('source_commit')
        value['source_sha256'].pop('slam_training.py')
    if before!=after:
        raise ValueError('Extension changed data, model, initialization or training recipe')
    return {**saved,'identity':identity}


def assert_tree_close(expected, observed):
    if isinstance(expected,torch.Tensor):
        torch.testing.assert_close(expected,observed,rtol=1e-5,atol=1e-6)
    elif isinstance(expected,dict):
        if expected.keys()!=observed.keys():raise AssertionError('Continuation state keys differ')
        for key in expected:assert_tree_close(expected[key],observed[key])
    elif isinstance(expected,(list,tuple)):
        if len(expected)!=len(observed):raise AssertionError('Continuation state length differs')
        for a,b in zip(expected,observed):assert_tree_close(a,b)
    elif isinstance(expected,np.ndarray):np.testing.assert_array_equal(expected,observed)
    else:
        if expected!=observed:raise AssertionError('Continuation scalar differs')


def model_fingerprint(model):
    h=hashlib.sha256()
    for name,value in model.state_dict().items():
        h.update(name.encode());h.update(value.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def resume_preflight(model, optimizer, data, identity, proof, *, map_mode, guard,
                     epoch=0, wall_seconds=0., device='mps'):
    """Real update, file restore and identical next update; restore the starting state."""
    mps=device=='mps';model.train()
    original=capture_checkpoint(model,optimizer,identity,epoch,wall_seconds,mps=mps)
    probe={k:v[:min(32,len(data['actions']))] for k,v in data.items()}
    before=cpu_tree(dict(model.named_parameters()))
    def update():return run_episode(model,optimizer,probe,training=True,map_mode=map_mode,guard=guard,device=device)
    update()
    changed=[n for n,p in model.named_parameters() if not torch.equal(before[n],p.detach().cpu())]
    for prefix in ('backbone.','visual.','telemetry.','memory.','control.','map_encoder.'):
        if not any(n.startswith(prefix) for n in changed):raise RuntimeError('Preflight did not update '+prefix)
    # Zero-input convolution weights may have exactly zero gradients; existence
    # and finiteness are enforced by finite_gradients, not a nonzero test.
    proof=Path(proof)
    if proof.exists():raise RuntimeError('Preserve previous preflight proof')
    torch.save(capture_checkpoint(model,optimizer,identity,epoch,wall_seconds,mps=mps),proof)
    expected_metrics=update();expected=capture_checkpoint(model,optimizer,identity,epoch,wall_seconds,mps=mps)
    restore_checkpoint(torch.load(proof,map_location='cpu',weights_only=False),model,optimizer,identity,mps=mps)
    observed_metrics=update();observed=capture_checkpoint(model,optimizer,identity,epoch,wall_seconds,mps=mps)
    np.testing.assert_allclose(expected_metrics[0],observed_metrics[0],rtol=1e-5,atol=1e-6)
    for key in ('model','optimizer','torch_rng','mps_rng','python_rng','numpy_rng'):
        assert_tree_close(expected[key],observed[key])
    restore_checkpoint(original,model,optimizer,identity,mps=mps)
    proof.unlink()
    return changed


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('data','output','nas','initial-backbone'):p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--initial-backbone-sha256',required=True)
    p.add_argument('--map-mode',choices=MAP_MODES,required=True)
    p.add_argument('--resume',type=Path);p.add_argument('--epochs',type=int,default=25)
    p.add_argument('--extension-parent',type=Path)
    p.add_argument('--extension-parent-sha256')
    p.add_argument('--wall-seconds',type=float,default=10800.)
    p.add_argument('--seed',type=int,default=20261109)
    args=p.parse_args(argv)
    if bool(args.extension_parent)!=bool(args.extension_parent_sha256):
        raise ValueError('Extension requires both parent path and SHA256')
    validate_budget(args.epochs,args.wall_seconds,extension=bool(args.extension_parent));strict_mps()
    trainer_contract=EXTENSION_CONTRACT if args.extension_parent else TRAINER_CONTRACT
    args.nas=verified_nas_path(args.nas)
    if args.output.resolve().is_relative_to(Path('/Volumes')):raise ValueError('Active training must remain local')
    args.output.mkdir(parents=True,exist_ok=True)
    if not args.resume and any(args.output.iterdir()):raise RuntimeError('New SLAM arm requires an empty run directory')
    lock=args.output/'run.lock';fd=os.open(lock,os.O_CREAT|os.O_EXCL|os.O_WRONLY)
    os.write(fd,str(os.getpid()).encode());os.close(fd)
    started=time.monotonic();initial_swap=swapouts();cumulative_before=0.;last_epoch=0
    def elapsed():return cumulative_before+time.monotonic()-started
    def guard():
        if elapsed()>=args.wall_seconds:raise RuntimeError('SLAM cumulative wall cap reached; previous epoch is resumable')
        if swapouts()>initial_swap:raise RuntimeError('New swapouts; SLAM arm stopped')
    def status(**values):
        atomic_json(args.output/'status.json',dict(model_contract=MODEL_CONTRACT,trainer_contract=trainer_contract,
            map_mode=args.map_mode,device='mps',simulator_only=True,cumulative_wall_seconds=elapsed(),
            elapsed=time.monotonic()-started,last_complete_epoch=last_epoch,**values))
    try:
        status(stage='preparing',epochs=args.epochs)
        torch.set_num_threads(4);torch.manual_seed(args.seed);random.seed(args.seed);np.random.seed(args.seed)
        initial_hash=digest(args.initial_backbone)
        if initial_hash!=args.initial_backbone_sha256:raise ValueError('Original backbone SHA256 mismatch')
        datasets={};seen=set()
        manifests={s:digest(args.data/s/'manifest.json') for s in ('train','validation')}
        for split in ('train','validation'):
            datasets[split]=manifest_records(args.data/split/'manifest.json',split,seen,guard)
        from .slam_experiment import source_identity
        identity=dict(trainer_contract=trainer_contract,model_contract=MODEL_CONTRACT,map_mode=args.map_mode,
            initial_checkpoint_sha256=initial_hash,manifests=manifests,dataset_source_hashes=source_identity(),
            source_sha256={name:digest(Path(__file__).with_name(name)) for name in
                ('slam_training.py','slam_model.py','velocity_training.py','levit_training.py')},
            source_commit=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),
            chunk_size=CHUNK_SIZE,vision_lr=1e-5,head_lr=3e-4,seed=args.seed,simulator_only=True)
        model=SlamVelocityPolicy()
        initialization=load_initial_backbone(model,torch.load(args.initial_backbone,map_location='cpu',weights_only=False))
        initialization['fresh_components']=['visual','telemetry13','map_encoder','memory_gru512','control3']
        identity['initialization']=initialization
        identity['initialized_model_sha256']=model_fingerprint(model)
        if not all(p.requires_grad for p in model.parameters()):raise RuntimeError('All SLAM weights must be trainable')
        model.to('mps');optimizer=optimizer_for(model);first_epoch=1
        parent=None
        if args.extension_parent:
            if digest(args.extension_parent)!=args.extension_parent_sha256:
                raise ValueError('Extension parent checkpoint SHA256 mismatch')
            parent=torch.load(args.extension_parent,map_location='cpu',weights_only=False)
            identity['extension']=dict(parent_sha256=args.extension_parent_sha256,
                parent_identity=parent['identity'],parent_epoch=25,maximum_epoch=75,
                transition='budget-only; preserve model, optimizer and all RNG states')
            parent=extend_checkpoint(parent,identity,args.extension_parent_sha256)
        if args.resume:
            saved=torch.load(args.resume,map_location='cpu',weights_only=False)
            restore_checkpoint(saved,model,optimizer,identity)
            last_epoch=saved['epoch'];first_epoch=last_epoch+1;cumulative_before=float(saved['cumulative_wall_seconds'])
            del saved
        elif parent is not None:
            restore_checkpoint(parent,model,optimizer,identity)
            last_epoch=parent['epoch'];first_epoch=last_epoch+1
            cumulative_before=float(parent['cumulative_wall_seconds'])
        del parent
        guard()
        probe=load_episode(datasets['train'][0]['path'])
        changed=resume_preflight(model,optimizer,probe,identity,args.output/'resume-preflight.pt',
            map_mode=args.map_mode,guard=guard,epoch=first_epoch-1,wall_seconds=elapsed())
        del probe;release_cache()
        atomic_json(args.output/'preflight.json',dict(passed=True,identity=identity,initialization=initialization,
            changed_parameters=changed,continuation_tolerance=dict(rtol=1e-5,atol=1e-6)))
        for epoch in range(first_epoch,args.epochs+1):
            epoch_started=time.monotonic();metrics={}
            for split in ('train','validation'):
                training=split=='train';model.train(training);order=list(datasets[split])
                if training:random.Random(args.seed+epoch).shuffle(order)
                squared=np.zeros(3);frames=updates=0;split_started=time.monotonic()
                for position,entry in enumerate(order):
                    guard()
                    if digest(entry['path'])!=entry['sha256']:raise RuntimeError('SLAM dataset changed')
                    data=load_episode(entry['path'])
                    errors,n,steps=run_episode(model,optimizer,data,training=training,map_mode=args.map_mode,guard=guard)
                    squared+=errors;frames+=n;updates+=steps;del data;release_cache()
                    status(stage=split,epoch=epoch,epochs=args.epochs,episodes_done=position+1,
                        episodes_total=len(order),frames=frames,optimizer_steps=updates,mse=float(squared.sum()/(frames*3)),
                        samples_per_second=frames/max(time.monotonic()-split_started,1e-9),
                        allocated_bytes=torch.mps.current_allocated_memory(),driver_bytes=torch.mps.driver_allocated_memory())
                if frames!=sum(r['frames'] for r in order):raise RuntimeError('SLAM flight exposure differs')
                metrics[split]=dict(mse=float(squared.sum()/(frames*3)),rmse_per_action=np.sqrt(squared/frames).tolist(),
                    frames=frames,optimizer_steps=updates)
            guard();destination=args.output/f'epoch-{epoch:03d}.pt'
            if destination.exists():raise RuntimeError('Preserve completed SLAM epoch')
            temporary=destination.with_suffix('.tmp')
            torch.save(capture_checkpoint(model,optimizer,identity,epoch,elapsed()),temporary);temporary.replace(destination)
            checksum=mirror_file(destination,args.nas);last_epoch=epoch
            record=dict(epoch=epoch,epoch_seconds=time.monotonic()-epoch_started,metrics=metrics,
                model_contract=MODEL_CONTRACT,map_mode=args.map_mode,checkpoint_sha256=checksum,nas_verified=True,
                cumulative_wall_seconds=elapsed(),new_swapouts=swapouts()-initial_swap)
            record_path=args.output/f'epoch-{epoch:03d}.json';atomic_json(record_path,record);mirror_file(record_path,args.nas)
            print(json.dumps(record,allow_nan=False),flush=True);release_cache()
        status(stage='complete',epoch=last_epoch,epochs=args.epochs)
    except Exception as exc:
        status(stage='stopped',epoch=last_epoch,epochs=args.epochs,reason=str(exc));raise
    finally:lock.unlink(missing_ok=True)


if __name__=='__main__':main()
