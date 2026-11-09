"""Explicit bounded pilot/continuation training; strict Studio MPS, no fallback."""
from __future__ import annotations

import argparse
import gc
import json
import math
import os
from pathlib import Path
import random
import shutil
import subprocess
import time

import numpy as np
import torch

from .velocity_model import VelocityPolicy, MODEL_CONTRACT
from .levit_training import atomic_json, digest, mount_check, swapouts

TRAINER_CONTRACT = 'velocity-raw-rgb-flight-tbptt128-pilot-v1'
CONTINUATION_CONTRACT = 'velocity-raw-rgb-flight-tbptt128-continuation-v2'
MAX_DAGGER_FRACTION = .25
OLD_MODEL_CONTRACT = 'levit224-gru512-state13-prevaction4-attitude20hz-v1'
CHUNK_SIZE = 128
VISION_LR = 1e-5
HEAD_LR = 3e-4


def validate_budget(epochs, wall_seconds, run_kind='pilot'):
    if run_kind not in ('pilot', 'continuation'):
        raise ValueError('Unknown velocity run kind')
    max_epochs, max_seconds = (5, 3600) if run_kind == 'pilot' else (100, 36000)
    if type(epochs) is not int or not 1 <= epochs <= max_epochs:
        raise ValueError(f'Velocity {run_kind} permits one to {max_epochs} total epochs')
    if not math.isfinite(wall_seconds) or not 1 <= wall_seconds <= max_seconds:
        raise ValueError(f'Velocity {run_kind} permits at most {max_seconds} cumulative wall seconds')


def strict_mps():
    if not torch.backends.mps.is_available() or os.environ.get('PYTORCH_ENABLE_MPS_FALLBACK') != '0':
        raise RuntimeError('Strict MPS required with PYTORCH_ENABLE_MPS_FALLBACK=0; no CPU/CUDA fallback')


def cpu_tree(value):
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().clone()
    if isinstance(value, dict):
        return {k: cpu_tree(v) for k, v in value.items()}
    if isinstance(value, list):
        return [cpu_tree(v) for v in value]
    if isinstance(value, tuple):
        return tuple(cpu_tree(v) for v in value)
    return value


def load_initial_backbone(model, checkpoint):
    """Copy only original initialized ImageNet backbone, never old control weights."""
    metadata = checkpoint.get('metadata', {})
    if metadata.get('model_contract') != OLD_MODEL_CONTRACT:
        raise ValueError('Initial backbone must use the original LeViT initialized checkpoint contract')
    if checkpoint.get('trained', False) or checkpoint.get('epoch', 0) > 0:
        raise ValueError('Initial backbone must be the original untrained initialization')
    state = checkpoint.get('model', {})
    backbone = {key[len('backbone.'):]: value for key, value in state.items() if key.startswith('backbone.')}
    if not backbone:
        raise ValueError('Initialized checkpoint contains no backbone')
    model.backbone.load_state_dict(backbone, strict=True)
    return {'copied': 'backbone_only', 'source_model_contract': metadata['model_contract'],
            'fresh_components': ['visual', 'telemetry13', 'memory_gru512', 'control3']}


def load_initial_policy(model, checkpoint):
    """Explicit model-only fork: optimizer/RNG are deliberately newly initialized."""
    if checkpoint.get('metadata', {}).get('model_contract') != MODEL_CONTRACT:
        raise ValueError('Initial policy contract differs')
    if checkpoint.get('trained') is not True or type(checkpoint.get('epoch')) is not int or checkpoint['epoch'] < 1:
        raise ValueError('Initial policy must be a trained completed-epoch velocity checkpoint')
    if not isinstance(checkpoint.get('identity'), dict):
        raise ValueError('Initial policy requires its source/dataset identity')
    state = checkpoint.get('model', {})
    if not state or any(not torch.isfinite(value).all() for value in state.values()):
        raise ValueError('Initial policy weights must be finite')
    model.load_state_dict(state, strict=True)
    return dict(copied='full_velocity_policy_only', optimizer='fresh_adamw', rng='fresh_seeded',
        parent_epoch=checkpoint['epoch'], parent_identity=checkpoint['identity'],
        parent_cumulative_wall_seconds=checkpoint.get('cumulative_wall_seconds'))


def load_episode(path):
    with np.load(path, allow_pickle=False) as arrays:
        # Reject action-history arrays so old labels cannot be silently repurposed.
        if 'previous_actions' in arrays:
            raise ValueError('Velocity dataset must not contain previous action inputs')
        data = {k: torch.from_numpy(arrays[v].copy()) for k, v in
                [('images', 'frames'), ('state', 'state'), ('actions', 'actions')]}
    n = len(data['actions'])
    if n < 1 or data['images'].dtype != torch.uint8 or data['images'].shape != (n,224,224,3):
        raise ValueError('Expected ordered raw uint8 RGB episode')
    for name, width in [('state',13),('actions',3)]:
        value = data[name]
        if value.shape != (n,width) or not value.is_floating_point() or not torch.isfinite(value).all():
            raise ValueError(f'Invalid velocity episode {name}')
    if data['actions'].abs().max() > 1.000001:
        raise ValueError('Velocity targets must be normalized to [-1,1]')
    return data


def manifest_records(path, split, seen, guard=lambda: None):
    from .velocity_collection import validate_manifest, source_identity
    manifest = validate_manifest(path, require_complete=True, expected_source_hashes=source_identity())
    contract = manifest.get('model_contract', manifest.get('contract'))
    if manifest.get('status') != 'complete' or manifest.get('split') != split or contract != MODEL_CONTRACT:
        raise ValueError('Complete velocity-contract split manifest required')
    root = path.parent.resolve()
    records = []
    split_seeds = set()
    layouts = set()
    episode_ids = set()
    for record in manifest['episodes']:
        guard()
        if not record.get('eligible_for_training') or record['seed'] in seen:
            raise ValueError('Ineligible or overlapping train/validation layout seed')
        split_seeds.add(record['seed'])
        layouts.add(record['layout_id'])
        episode_id = record.get('episode_id', record['directory'])
        if episode_id in episode_ids:
            raise ValueError('Duplicate flight identity')
        episode_ids.add(episode_id)
        source = (root / record['directory'] / 'arrays.npz').resolve()
        if not source.is_relative_to(root) or digest(source) != record['files']['arrays.npz']['sha256']:
            raise ValueError('Episode path/hash mismatch')
        records.append(dict(path=source, frames=int(record['n']), seed=record['seed'],
                            sha256=record['files']['arrays.npz']['sha256']))
    if len(records) != 32 or len(layouts) != 8 or len(split_seeds) != 8:
        raise ValueError('Pilot requires exactly 32 flights and eight layouts per split')
    seen.update(split_seeds)
    return records



def validate_dataset_sources(data):
    """Both splits must come from the same newly pinned teacher and simulator."""
    from .velocity_collection import source_identity
    sources = {split: json.loads((Path(data)/split/'manifest.json').read_text())['source_hashes']
               for split in ('train', 'validation')}
    if sources['train'] != sources['validation']:
        raise ValueError('Train/validation source identities differ; recollect both splits')
    if sources['train'] != source_identity():
        raise ValueError('Dataset source identity differs from pinned current source')
    return sources['train']


def expanded_records(path, base_sources, seen, guard=lambda: None):
    """An explicitly versioned train-only curriculum; frozen validation is untouched."""
    from .velocity_curriculum import validate_manifest, source_identity
    path = Path(path)
    if path.is_dir():
        path /= 'manifest.json'
    manifest = validate_manifest(path, require_complete=True, expected_source_hashes=source_identity())
    if manifest.get('split') != 'train' or manifest.get('contract') != MODEL_CONTRACT:
        raise ValueError('Expanded curriculum must be train-only with matching velocity contract')
    if any(manifest['source_hashes'].get(name) != sha for name,sha in base_sources.items()):
        raise ValueError('Expanded teacher/simulator source differs from base curriculum')
    records, seeds, layouts, directories = [], set(), set(), set()
    root = path.parent.resolve()
    for record in manifest['episodes']:
        guard()
        if not record.get('eligible_for_training') or record['seed'] in seen:
            raise ValueError('Expanded curriculum is ineligible or overlaps reserved/base layouts')
        source = (root / record['directory'] / 'arrays.npz').resolve()
        sha = record['files']['arrays.npz']['sha256']
        if not source.is_relative_to(root) or source in directories or digest(source) != sha:
            raise ValueError('Expanded curriculum path/hash differs or repeats')
        directories.add(source); seeds.add(record['seed']); layouts.add(record['layout_id'])
        records.append(dict(path=source, frames=int(record['n']), seed=record['seed'],
                            sha256=sha, expanded=True))
    if len(records) != 128 or len(seeds) != 32 or len(layouts) != 32:
        raise ValueError('Expanded curriculum requires 128 flights on 32 training layouts')
    seen.update(seeds)
    return records, dict(manifest_sha256=digest(path), flights=len(records), layouts=len(layouts))


def dagger_records(paths, base_sources, train_seeds, validation_seeds, guard=lambda: None):
    """Qualify training-only learner visits; preserve failed raw records separately."""
    if not paths:
        return [], []
    from .velocity_dagger import validated_eligible_records, source_identity
    records, identities, seen_hashes = [], [], set()
    if len(paths) > 4:
        raise ValueError('At most four auxiliary correction collections per stage')
    for path in paths:
        path = Path(path)
        if path.is_dir():
            path /= 'manifest.json'
        guard()
        eligible = validated_eligible_records(path, min_eligible=16, expected_source_hashes=source_identity())
        manifest = json.loads(path.read_text())
        if manifest.get('split') != 'train' or manifest.get('contract') != MODEL_CONTRACT:
            raise ValueError('Auxiliary corrections must use the training velocity contract')
        if any(manifest['source_hashes'].get(name) != sha for name,sha in base_sources.items()):
            raise ValueError('Auxiliary teacher/simulator source differs from base curriculum')
        for name in ('velocity_dagger.py', 'velocity_model.py'):
            if manifest['source_hashes'].get(name) != digest(Path(__file__).with_name(name)):
                raise ValueError('Auxiliary collector/model source differs from current source')
        parent_sha = manifest.get('checkpoint_sha256')
        if not isinstance(parent_sha, str) or len(parent_sha) != 64:
            raise ValueError('Auxiliary corrections require actor checkpoint provenance')
        identities.append(dict(manifest_sha256=digest(path), actor_checkpoint_sha256=parent_sha,
                               eligible_flights=len(eligible), rejected_flights=len(manifest['episodes'])-len(eligible)))
        root = path.parent.resolve()
        for record in eligible:
            guard()
            if record['seed'] not in train_seeds or record['seed'] in validation_seeds:
                raise ValueError('Auxiliary correction seed must belong only to training layouts')
            if not record.get('eligible_for_training'):
                raise ValueError('Auxiliary correction episode is ineligible')
            source = (root / record['directory'] / 'arrays.npz').resolve()
            sha = record['files']['arrays.npz']['sha256']
            if not source.is_relative_to(root) or digest(source) != sha or sha in seen_hashes:
                raise ValueError('Auxiliary correction path/hash is invalid or duplicated')
            seen_hashes.add(sha)
            records.append(dict(path=source, frames=int(record['n']), seed=record['seed'], sha256=sha,
                                auxiliary=True, actor_checkpoint_sha256=parent_sha))
    return records, identities


def epoch_records(base, auxiliary, *, training, seed, epoch):
    """Keep every base flight; add whole causal flights within a 25% frame cap."""
    records = list(base)
    if not training:
        return records
    rng = random.Random(seed + 100003 * epoch)
    candidates = list(auxiliary)
    rng.shuffle(candidates)
    frame_budget = sum(record['frames'] for record in base) // 3
    added = 0
    for record in candidates:
        if record['frames'] <= 0:
            raise ValueError('Auxiliary flight must be nonempty')
        if added + record['frames'] <= frame_budget:
            records.append(record)
            added += record['frames']
    if auxiliary and not added:
        raise ValueError('No whole auxiliary flight fits the 25% training-frame cap')
    rng.shuffle(records)
    return records


def finite_gradients(model):
    missing = []
    for name, parameter in model.named_parameters():
        if parameter.requires_grad:
            if parameter.grad is None:
                missing.append(name)
            elif not torch.isfinite(parameter.grad).all():
                raise RuntimeError(f'Non-finite gradient: {name}')
    if missing:
        raise RuntimeError(f'Trainable parameters without gradients: {missing}')


def optimizer_for(model):
    return torch.optim.AdamW([
        {'params': list(model.backbone.parameters()), 'lr': VISION_LR},
        {'params': [p for n,p in model.named_parameters() if not n.startswith('backbone.')], 'lr': HEAD_LR},
    ], weight_decay=1e-4)


def forward_chunk(model, data, hidden):
    outputs, hidden = model.sequence(data['images'][None],data['state'][None],hidden=hidden)
    return outputs[0], hidden


def run_episode(model, optimizer, data, *, training, guard, device='mps', chunk_size=CHUNK_SIZE):
    """Carry recurrent state chronologically across chunks; zero only per flight."""
    hidden = model.initial_state(1)
    squared = np.zeros(3, dtype=np.float64)
    frames = updates = 0
    for offset in range(0,len(data['actions']),chunk_size):
        guard()
        batch = {k: v[offset:offset+chunk_size].to(device) for k,v in data.items()}
        with torch.set_grad_enabled(training):
            prediction, candidate = forward_chunk(model,batch,hidden)
            errors = (prediction-batch['actions']).square()
            loss = errors.mean()
            if not torch.isfinite(loss):
                raise RuntimeError('Non-finite loss')
            if training:
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                finite_gradients(model)
                torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
            hidden = candidate.detach()
        squared += errors.detach().sum(0).cpu().numpy()
        frames += len(prediction)
        updates += int(training)
        del batch,prediction,candidate,errors,loss
    del hidden
    return squared,frames,updates


def capture_checkpoint(model, optimizer, identity, epoch, wall_seconds, *, mps=True):
    return cpu_tree(dict(model=model.state_dict(), optimizer=optimizer.state_dict(), identity=identity,
        metadata=model.metadata(), epoch=epoch, trained=epoch > 0,
        cumulative_wall_seconds=wall_seconds, torch_rng=torch.get_rng_state(),
        mps_rng=torch.mps.get_rng_state() if mps else None,
        python_rng=random.getstate(), numpy_rng=np.random.get_state()))


def restore_checkpoint(saved, model, optimizer, identity, *, mps=True):
    if saved.get('identity') != identity or saved.get('metadata',{}).get('model_contract') != MODEL_CONTRACT:
        raise ValueError('Resume identity/contract mismatch')
    model.load_state_dict(saved['model'],strict=True)
    optimizer.load_state_dict(saved['optimizer'])
    torch.set_rng_state(saved['torch_rng'])
    if mps:
        torch.mps.set_rng_state(saved['mps_rng'])
    random.setstate(saved['python_rng'])
    np.random.set_state(saved['numpy_rng'])


def release_cache():
    gc.collect()
    torch.mps.synchronize()
    torch.mps.empty_cache()


def verified_nas_path(path):
    mount_check()
    resolved = path.resolve()
    root = Path('/Volumes/ML_Checkpoints/drone-model').resolve()
    if not resolved.is_relative_to(root) or resolved == root:
        raise ValueError('NAS run path must be below the verified drone-model mount')
    return resolved


def mirror_file(source, nas):
    nas = verified_nas_path(nas)
    # Never mkdir until the real SMB mount has been verified.
    nas.mkdir(parents=True,exist_ok=True)
    destination = nas / source.name
    checksum = digest(source)
    if destination.exists():
        if digest(destination) != checksum:
            raise RuntimeError('Refusing to overwrite a different NAS artifact')
        return checksum
    partial = destination.with_suffix(destination.suffix+'.partial')
    shutil.copyfile(source,partial)
    if digest(partial) != checksum:
        raise RuntimeError('NAS artifact hash mismatch')
    verified_nas_path(nas)
    partial.replace(destination)
    if digest(destination) != checksum:
        raise RuntimeError('NAS published artifact hash mismatch')
    return checksum


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('data','output','nas'):
        parser.add_argument('--'+name,type=Path,required=True)
    initialization_group = parser.add_mutually_exclusive_group(required=True)
    initialization_group.add_argument('--initial-backbone',type=Path)
    initialization_group.add_argument('--initial-policy',type=Path)
    parser.add_argument('--run-kind',choices=('pilot','continuation'),default='pilot')
    parser.add_argument('--resume',type=Path)
    parser.add_argument('--initial-backbone-sha256',help='Optional explicit original initialization hash pin')
    parser.add_argument('--initial-policy-sha256',help='Required hash for an explicit fresh-optimizer policy fork')
    parser.add_argument('--expanded-data',type=Path,help='Validated explicit expanded train curriculum manifest')
    parser.add_argument('--dagger-data',type=Path,action='append',default=[],
                        help='Validated training-only learner correction manifest; repeat at most four times')
    parser.add_argument('--epochs',type=int,default=5)
    parser.add_argument('--wall-seconds',type=float,default=3600.)
    parser.add_argument('--seed',type=int,default=20261108)
    args = parser.parse_args(argv)
    validate_budget(args.epochs,args.wall_seconds,args.run_kind)
    if args.initial_policy and (args.run_kind != 'continuation' or not args.initial_policy_sha256):
        raise ValueError('--initial-policy requires --run-kind continuation and --initial-policy-sha256')
    if (args.dagger_data or args.expanded_data) and args.run_kind != 'continuation':
        raise ValueError('Expanded curriculum/corrections require an explicit continuation run')
    trainer_contract = CONTINUATION_CONTRACT if args.run_kind == 'continuation' else TRAINER_CONTRACT
    strict_mps()
    args.nas = verified_nas_path(args.nas)
    args.output.mkdir(parents=True,exist_ok=True)
    if not args.resume and any(args.output.iterdir()):
        raise RuntimeError('New velocity training stage requires a new empty run directory')
    lock = args.output/'run.lock'
    fd = os.open(lock,os.O_CREAT|os.O_EXCL|os.O_WRONLY)
    os.write(fd,str(os.getpid()).encode());os.close(fd)
    started = time.monotonic()
    initial_swap = swapouts()
    cumulative_before = 0.
    last_epoch = 0
    def elapsed():
        return cumulative_before+time.monotonic()-started
    def guard():
        if elapsed() >= args.wall_seconds:
            raise RuntimeError('Cumulative training-stage wall cap reached; last complete epoch is resumable')
        if swapouts() > initial_swap:
            raise RuntimeError('New system swapouts; stopped to preserve memory headroom')
    def status(**values):
        atomic_json(args.output/'status.json',dict(model_contract=MODEL_CONTRACT,trainer_contract=trainer_contract,run_kind=args.run_kind,
            device='mps',simulator_only=True,cumulative_wall_seconds=elapsed(),
            elapsed=time.monotonic()-started,last_complete_epoch=last_epoch,**values))
    try:
        status(stage='preparing',epochs=args.epochs)
        torch.set_num_threads(4)
        torch.manual_seed(args.seed);random.seed(args.seed);np.random.seed(args.seed)
        initial_path = args.initial_policy or args.initial_backbone
        initial_hash = digest(initial_path)
        expected_hash = args.initial_policy_sha256 if args.initial_policy else args.initial_backbone_sha256
        if expected_hash and expected_hash != initial_hash:
            raise ValueError('Explicit initialization SHA256 mismatch')
        base_sources = validate_dataset_sources(args.data)
        datasets = {};seen = set()
        manifest_hashes = {s: digest(args.data/s/'manifest.json') for s in ('train','validation')}
        for split in ('train','validation'):
            datasets[split] = manifest_records(args.data/split/'manifest.json',split,seen,guard)
        expanded_identity = None
        if args.expanded_data:
            expanded, expanded_identity = expanded_records(args.expanded_data,base_sources,seen,guard)
            datasets['train'].extend(expanded)
        auxiliary, auxiliary_identities = dagger_records(args.dagger_data,base_sources,
            {record['seed'] for record in datasets['train']},
            {record['seed'] for record in datasets['validation']},guard)
        identity = dict(trainer_contract=trainer_contract,model_contract=MODEL_CONTRACT,
            run_kind=args.run_kind, initialization_kind='policy_fork_fresh_optimizer' if args.initial_policy else 'original_backbone',
            initial_checkpoint_sha256=initial_hash,manifests=manifest_hashes,
            expanded_curriculum=expanded_identity,
            auxiliary_collections=auxiliary_identities, max_auxiliary_frame_fraction=MAX_DAGGER_FRACTION,
            source_sha256={name:digest(Path(__file__).with_name(name)) for name in
                (('velocity_training.py','velocity_model.py','velocity_collection.py','velocity_control.py','velocity_dagger.py','levit_training.py')
                 + (('velocity_curriculum.py',) if args.expanded_data else ()))},
            source_commit=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),
            chunk_size=CHUNK_SIZE,vision_lr=VISION_LR,head_lr=HEAD_LR,seed=args.seed,
            simulator_only=True,altitude_target_m=1.)
        model = VelocityPolicy()
        original = torch.load(initial_path,map_location='cpu',weights_only=False)
        initialization = load_initial_policy(model,original) if args.initial_policy else load_initial_backbone(model,original)
        identity['initialization'] = initialization
        del original
        model.to('mps')
        optimizer = optimizer_for(model)
        first_epoch = 1
        if args.resume:
            saved = torch.load(args.resume,map_location='cpu',weights_only=False)
            restore_checkpoint(saved,model,optimizer,identity)
            first_epoch = int(saved['epoch'])+1
            last_epoch = int(saved['epoch'])
            cumulative_before = float(saved['cumulative_wall_seconds'])
            del saved
        guard()
        # Real backward/update + file save/load + next update prove continuation.
        # Restore the exact original model/optimizer/RNG after the proof.
        original = capture_checkpoint(model,optimizer,identity,first_epoch-1,elapsed())
        probe = load_episode(datasets['train'][0]['path'])
        probe = {k:v[:min(32,len(probe['actions']))] for k,v in probe.items()}
        model.train()
        before = cpu_tree(dict(model.named_parameters()))
        def update():
            return run_episode(model,optimizer,probe,training=True,guard=guard)
        update()
        changed = [n for n,p in model.named_parameters() if not torch.equal(before[n],p.detach().cpu())]
        for prefix in ('backbone.','visual.','telemetry.','memory.','control.'):
            if not any(n.startswith(prefix) for n in changed):
                raise RuntimeError(f'Preflight did not update {prefix}')
        del before
        proof = args.output/'resume-preflight.pt'
        torch.save(capture_checkpoint(model,optimizer,identity,first_epoch-1,elapsed()),proof)
        expected_metrics = update()
        expected = cpu_tree(model.state_dict())
        expected_optimizer = cpu_tree(optimizer.state_dict())
        restore_checkpoint(torch.load(proof,map_location='cpu',weights_only=False),model,optimizer,identity)
        observed_metrics = update()
        np.testing.assert_allclose(expected_metrics[0],observed_metrics[0],rtol=1e-5,atol=1e-6)
        for name,value in expected.items():
            torch.testing.assert_close(value,model.state_dict()[name].detach().cpu(),rtol=1e-5,atol=1e-6)
        observed_optimizer = cpu_tree(optimizer.state_dict())
        for key,state in expected_optimizer['state'].items():
            for name,value in state.items():
                torch.testing.assert_close(value,observed_optimizer['state'][key][name],rtol=1e-5,atol=1e-6)
        restore_checkpoint(original,model,optimizer,identity)
        proof.unlink()
        del original,probe,expected,expected_optimizer,observed_optimizer
        release_cache()
        atomic_json(args.output/'preflight.json',dict(passed=True,initialization=initialization,
            changed_parameters=changed,identity=identity,continuation_tolerance=dict(rtol=1e-5,atol=1e-6)))
        for epoch in range(first_epoch,args.epochs+1):
            epoch_started = time.monotonic()
            metrics = {}
            for split in ('train','validation'):
                training = split == 'train'
                model.train(training)
                order = epoch_records(datasets[split],auxiliary,training=training,seed=args.seed,epoch=epoch)
                squared = np.zeros(3);frames = updates = auxiliary_frames = expanded_frames = 0
                split_started = time.monotonic()
                for position,entry in enumerate(order):
                    guard()
                    if digest(entry['path']) != entry['sha256']:
                        raise RuntimeError('Dataset changed during training stage')
                    data = load_episode(entry['path'])
                    errors,n,steps = run_episode(model,optimizer,data,training=training,guard=guard)
                    squared += errors;frames += n;updates += steps
                    auxiliary_frames += n if entry.get('auxiliary') else 0
                    expanded_frames += n if entry.get('expanded') else 0
                    del data
                    release_cache()
                    status(stage=split,epoch=epoch,epochs=args.epochs,episodes_done=position+1,
                        episodes_total=len(order),frames=frames,optimizer_steps=updates,auxiliary_frames=auxiliary_frames,expanded_frames=expanded_frames,
                        mse=float(squared.sum()/(frames*3)),samples_per_second=frames/max(time.monotonic()-split_started,1e-9),
                        allocated_bytes=torch.mps.current_allocated_memory(),driver_bytes=torch.mps.driver_allocated_memory())
                if frames != sum(r['frames'] for r in order):
                    raise RuntimeError('Flight frame exposure mismatch')
                metrics[split] = dict(mse=float(squared.sum()/(frames*3)),
                    rmse_per_action=np.sqrt(squared/frames).tolist(),frames=frames,optimizer_steps=updates,
                    auxiliary_frames=auxiliary_frames,auxiliary_fraction=auxiliary_frames/frames,
                    expanded_frames=expanded_frames)
            guard()
            destination = args.output/f'epoch-{epoch:03d}.pt'
            if destination.exists():
                raise RuntimeError('Refusing to overwrite completed local epoch')
            temporary = destination.with_suffix('.tmp')
            saved = capture_checkpoint(model,optimizer,identity,epoch,elapsed())
            torch.save(saved,temporary);del saved
            temporary.replace(destination)
            checksum = mirror_file(destination,args.nas)
            last_epoch = epoch
            record = dict(epoch=epoch,epoch_seconds=time.monotonic()-epoch_started,metrics=metrics,
                model_contract=MODEL_CONTRACT,checkpoint_sha256=checksum,nas_verified=True,
                cumulative_wall_seconds=elapsed(),new_swapouts=swapouts()-initial_swap)
            local_record = args.output/f'epoch-{epoch:03d}.json'
            atomic_json(local_record,record)
            mirror_file(local_record,args.nas)
            print(json.dumps(record,allow_nan=False),flush=True)
            release_cache()
        status(stage='complete',epoch=last_epoch,epochs=args.epochs)
    except Exception as exc:
        status(stage='stopped',epoch=last_epoch,epochs=args.epochs,reason=str(exc))
        raise
    finally:
        lock.unlink(missing_ok=True)


if __name__ == '__main__':
    main()
