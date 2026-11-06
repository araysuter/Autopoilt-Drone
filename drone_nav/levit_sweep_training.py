"""Fixed-budget raw-RGB sweep trainer. Strict Studio MPS; simulator only.

Every arm visits the same base episode slots and frame counts. Recovery replaces
at most one quarter of frames in each slot with eligible recovery chunks.
Memory resets at source boundaries; no frames or optimizer steps are added.
"""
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

from .levit_control_model import LevitControlPolicy, MODEL_CONTRACT
from .levit_training import atomic_json, chunk, digest, mount_check, swapouts

TRAINER_CONTRACT = 'levit-raw-sweep-fixed-slots-v1'
BASE_MANIFESTS = {'train': 'bdd9ad0c62fce4d56bddd3fb88ef64ca0d5fb7b8f0aff6c270e3ccf73a9aae57',
                  'validation': '04a5c765572c0de182b7bca6f5381af6611f39c90af4847e5d441d1315ad6317'}


def load_episode(path):
    with np.load(path, allow_pickle=False) as source:
        data = {k: torch.from_numpy(source[v].copy()) for k, v in
                [('images', 'frames'), ('state', 'state'),
                 ('previous_actions', 'previous_actions'), ('actions', 'actions')]}
    n = len(data['actions'])
    if n == 0 or data['images'].dtype != torch.uint8 or data['images'].shape != (n, 224, 224, 3):
        raise ValueError('Invalid RGB episode')
    for key, width in [('state', 13), ('previous_actions', 4), ('actions', 4)]:
        if data[key].shape != (n, width) or not data[key].is_floating_point() or not torch.isfinite(data[key]).all():
            raise ValueError(f'Invalid {key}')
    return data


def eligible_spans(mask):
    mask = np.asarray(mask)
    if mask.dtype != np.bool_ or mask.ndim != 1:
        raise ValueError('Eligibility mask must be boolean[N]')
    edges = np.diff(np.r_[False, mask, False].astype(np.int8))
    return list(zip(np.flatnonzero(edges == 1).tolist(), np.flatnonzero(edges == -1).tolist()))


def manifest_records(path, split, seen, guard, recovery=False):
    manifest = json.loads(path.read_text())
    if manifest.get('status') != 'complete' or manifest.get('split') != split:
        raise ValueError('Only complete manifests with the requested split are allowed')
    records = []
    root = path.parent.resolve()
    for record in manifest['episodes']:
        guard()
        if not record.get('eligible_for_training') or record['seed'] in seen:
            raise ValueError('Ineligible or overlapping episode seed')
        seen.add(record['seed'])
        source = (root / record['directory'] / 'arrays.npz').resolve()
        if not source.is_relative_to(root) or digest(source) != record['files']['arrays.npz']['sha256']:
            raise ValueError('Episode path/hash mismatch')
        data = load_episode(source)
        entry = {'path': source, 'frames': len(data['actions']), 'seed': record['seed']}
        if recovery:
            with np.load(source, allow_pickle=False) as arrays:
                mask = arrays['eligible_for_training']
                if mask.shape != (entry['frames'],):
                    raise ValueError('Eligibility mask length mismatch')
                entry['spans'] = [(a, b) for a, b in eligible_spans(mask) if b > a]
        records.append(entry)
        del data
    if not records:
        raise ValueError('Empty manifest')
    return records


def replacement_frames(frames, chunk_size):
    """Whole prefix chunks only; both examples and updates stay fixed."""
    return (frames // (4 * chunk_size)) * chunk_size


def recovery_slot(data, start, stop, size=128):
    """Repeat a contiguous eligible span, resetting memory before every repeat."""
    length = min(stop - start, size)
    if length < 1:
        raise ValueError('Empty recovery span')
    indices = torch.arange(size) % length + start
    slot = {k: v[indices] for k, v in data.items()}
    slot['_reset'] = (torch.arange(size) % length == 0)
    return slot, max(0, size - length)


def forward_chunk(model, batch, hidden):
    if '_reset' not in batch:
        return chunk(model, batch, hidden)
    visual = model.encode(batch['images'])
    outputs = []
    resets = batch['_reset'].cpu().tolist()
    for index, reset in enumerate(resets):
        if reset:
            hidden = model.initial_state(1)
        prediction, hidden = model.forward_encoded(visual[index:index+1],
            batch['state'][index:index+1], batch['previous_actions'][index:index+1], hidden)
        outputs.append(prediction)
    return torch.cat(outputs), hidden


def finite_gradients(model):
    missing = []
    for name, parameter in model.named_parameters():
        if parameter.requires_grad:
            if parameter.grad is None:
                missing.append(name)
            elif not torch.isfinite(parameter.grad).all():
                raise RuntimeError(f'Non-finite gradient: {name}')
    if missing:
        raise RuntimeError(f'Trainable parameters without gradient: {missing}')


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


def release_cache():
    gc.collect()
    torch.mps.synchronize()
    torch.mps.empty_cache()


def run_segment(model, optimizer, data, start, stop, chunk_size, weights, training, guard):
    hidden = model.initial_state(1)
    squared = np.zeros(4, dtype=np.float64)
    count = steps = 0
    for offset in range(start, stop, chunk_size):
        guard()
        batch = {k: v[offset:min(offset + chunk_size, stop)].to('mps') for k, v in data.items()}
        with torch.set_grad_enabled(training):
            prediction, next_hidden = forward_chunk(model, batch, hidden)
            errors = (prediction - batch['actions']).square()
            loss = (errors * weights).mean()
            if not torch.isfinite(loss):
                raise RuntimeError('Non-finite loss')
            if training:
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                finite_gradients(model)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
            hidden = next_hidden.detach()
        squared += errors.detach().sum(0).cpu().numpy()
        count += len(prediction)
        steps += int(training)
        del batch, prediction, next_hidden, errors, loss
    optimizer.zero_grad(set_to_none=True)
    del hidden
    return squared, count, steps


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ('data', 'initial', 'output', 'nas'):
        parser.add_argument('--' + flag, type=Path, required=True)
    parser.add_argument('--resume', type=Path)
    parser.add_argument('--recovery-data', type=Path, help='Complete train manifest, same arrays.npz schema')
    parser.add_argument('--vision-lr', type=float, default=1e-5)
    parser.add_argument('--action-weights', type=float, nargs=4, default=[1., 1., 1., 1.])
    parser.add_argument('--epochs', type=int, default=25)
    parser.add_argument('--wall-seconds', type=int, default=43200)
    parser.add_argument('--chunk-size', type=int, choices=[128], default=128)
    parser.add_argument('--seed', type=int, default=20261106)
    args = parser.parse_args(argv)
    if not 1 <= args.epochs <= 100 or not 300 <= args.wall_seconds <= 43200:
        raise ValueError('Invalid epoch or wall budget')
    if not math.isfinite(args.vision_lr) or not 0 < args.vision_lr <= 3e-5:
        raise ValueError('Invalid vision learning rate')
    if not all(math.isfinite(w) and w > 0 for w in args.action_weights):
        raise ValueError('Four positive finite action weights required')
    if not torch.backends.mps.is_available() or os.environ.get('PYTORCH_ENABLE_MPS_FALLBACK') != '0':
        raise RuntimeError('Strict MPS required; PYTORCH_ENABLE_MPS_FALLBACK=0')
    mount_check()
    args.nas = args.nas.resolve()
    if not args.nas.is_relative_to(Path('/Volumes/ML_Checkpoints/drone-model').resolve()):
        raise ValueError('NAS must be below verified drone-model mount')
    args.output.mkdir(parents=True, exist_ok=True)
    if not args.resume and any(args.output.iterdir()):
        raise RuntimeError('New runs require an empty output directory')
    lock = args.output / 'run.lock'
    fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    os.write(fd, str(os.getpid()).encode()); os.close(fd)
    started = time.monotonic()
    initial_swap = swapouts()
    def guard():
        if time.monotonic() - started > args.wall_seconds - 60:
            raise RuntimeError('Wall cap reached; last complete epoch is resumable')
        if swapouts() > initial_swap:
            raise RuntimeError('New system swapouts; stopped')
    def status(**values):
        atomic_json(args.output / 'status.json', dict(device='mps', simulator_only=True,
                    elapsed=time.monotonic() - started, **values))
    try:
        torch.set_num_threads(4)
        torch.manual_seed(args.seed); random.seed(args.seed); np.random.seed(args.seed)
        seen = set()
        datasets = {}
        manifests = {s: digest(args.data / s / 'manifest.json') for s in ('train', 'validation')}
        if manifests != BASE_MANIFESTS:
            raise ValueError('Requires independently audited base dataset')
        for split in ('train', 'validation'):
            datasets[split] = manifest_records(args.data / split / 'manifest.json', split, seen, guard)
        if args.recovery_data:
            from .levit_recovery_collection import validate_manifest
            validate_manifest(args.recovery_data, require_complete=True)
        recovery = manifest_records(args.recovery_data, 'train', seen, guard, recovery=True) if args.recovery_data else []
        recovery_windows = [(r['path'], a, b) for r in recovery for a, b in r['spans']]
        if recovery and not recovery_windows:
            raise ValueError('Recovery requires a nonempty contiguous eligible span')
        identity = dict(trainer_contract=TRAINER_CONTRACT, model_contract=MODEL_CONTRACT,
                        initial_sha256=digest(args.initial), trainer_sha256=digest(Path(__file__)),
                        model_source_sha256=digest(Path(__file__).with_name('levit_control_model.py')),
                        helper_source_sha256=digest(Path(__file__).with_name('levit_training.py')),
                        contract_source_sha256=digest(Path(__file__).with_name('attitude_contract.py')),
                        manifests=manifests, recovery_sha256=digest(args.recovery_data) if recovery else None,
                        chunk_size=128, vision_lr=args.vision_lr, head_lr=3e-4,
                        action_weights=args.action_weights, seed=args.seed,
                        source_commit=subprocess.check_output(['git', 'rev-parse', 'HEAD'], text=True).strip())
        initial = torch.load(args.initial, map_location='cpu', weights_only=False)
        if initial.get('epoch') != 76:
            raise ValueError('Sweep parent must be epoch76')
        if args.recovery_data:
            recovery_manifest = json.loads(args.recovery_data.read_text())
            if recovery_manifest.get('checkpoint_sha256') != identity['initial_sha256'] or recovery_manifest.get('checkpoint_epoch') != 76:
                raise ValueError('Recovery parent checkpoint mismatch')
        if initial['metadata']['model_contract'] != MODEL_CONTRACT:
            raise ValueError('Parent model contract mismatch')
        model = LevitControlPolicy(hover_fraction=4/9).to('mps')
        model.load_state_dict(initial['model']); model.configure_backbone(trainable=True)
        metadata = initial['metadata']
        del initial
        optimizer = torch.optim.AdamW([
            {'params': [p for n, p in model.named_parameters() if not n.startswith('backbone.')], 'lr': 3e-4},
            {'params': list(model.backbone.parameters()), 'lr': args.vision_lr}], weight_decay=1e-4)
        weights = torch.tensor(args.action_weights, device='mps')
        def checkpoint(epoch):
            return cpu_tree(dict(model=model.state_dict(), optimizer=optimizer.state_dict(),
                identity=identity, epoch=epoch, torch_rng=torch.get_rng_state(), mps_rng=torch.mps.get_rng_state(),
                python_rng=random.getstate(), numpy_rng=np.random.get_state(), trained=True, metadata=metadata))
        def restore(saved):
            model.load_state_dict(saved['model']); optimizer.load_state_dict(saved['optimizer'])
            torch.set_rng_state(saved['torch_rng']); torch.mps.set_rng_state(saved['mps_rng'])
            random.setstate(saved['python_rng']); np.random.set_state(saved['numpy_rng'])
        first = 1
        if args.resume:
            saved = torch.load(args.resume, map_location='cpu', weights_only=False)
            if saved['identity'] != identity:
                raise ValueError('Resume identity mismatch')
            restore(saved); first = saved['epoch'] + 1
            del saved
        # Real full-backbone finite update and save/load continuation, restored before epoch 1.
        original = checkpoint(first - 1)
        preflight_data = load_episode(datasets['train'][0]['path'])
        model.train()
        def probe():
            return run_segment(model, optimizer, preflight_data, 0, min(32, len(preflight_data['actions'])),
                               128, weights, True, guard)
        before = {name: p.detach().cpu().clone() for name, p in model.named_parameters()}
        probe()
        changed = [name for name, p in model.named_parameters() if not torch.equal(before[name], p.detach().cpu())]
        if not any(name.startswith('backbone.') for name in changed) or not any(name.startswith('control.') for name in changed):
            raise RuntimeError('Preflight did not update backbone and control weights')
        del before
        continuation = checkpoint(first - 1)
        proof = args.output / 'resume-preflight.pt'
        torch.save(continuation, proof)
        expected_metrics = probe(); expected = cpu_tree(model.state_dict())
        restore(torch.load(proof, map_location='cpu', weights_only=False))
        observed_metrics = probe()
        np.testing.assert_allclose(expected_metrics[0], observed_metrics[0], rtol=1e-5, atol=1e-6)
        for name, value in expected.items():
            torch.testing.assert_close(value, model.state_dict()[name].detach().cpu(), rtol=1e-5, atol=1e-6)
        restore(original)
        del original, continuation, expected, preflight_data
        proof.unlink()
        release_cache()
        atomic_json(args.output / 'preflight.json', dict(passed=True, changed_parameters=changed, identity=identity))
        for epoch in range(first, args.epochs + 1):
            metrics = {}
            for split in ('train', 'validation'):
                training = split == 'train'; model.train(training)
                order = list(range(len(datasets[split])))
                if training:
                    random.Random(args.seed + epoch).shuffle(order)
                recovery_rng = random.Random(args.seed + 100003 * epoch)
                squared = np.zeros(4); frames = steps = recovered = repeated = 0
                for slot, index in enumerate(order):
                    base = datasets[split][index]
                    replace = replacement_frames(base['frames'], 128) if training and recovery else 0
                    segments = []
                    if replace:
                        for _ in range(replace // 128):
                            path, first_valid, last_valid = recovery_rng.choice(recovery_windows)
                            length = min(128, last_valid - first_valid)
                            offset = recovery_rng.randint(first_valid, last_valid - length)
                            segments.append((path, offset, offset + length, True))
                    segments.append((base['path'], replace, base['frames'], False))
                    for path, start, stop, is_recovery in segments:
                        data = load_episode(path)
                        if is_recovery:
                            data, duplicates = recovery_slot(data, start, stop)
                            repeated += duplicates
                            start, stop = 0, 128
                        errors, n, updates = run_segment(model, optimizer, data, start, stop, 128, weights, training, guard)
                        squared += errors; frames += n; steps += updates
                        del data
                        release_cache()
                    recovered += replace
                    status(stage=split, epoch=epoch, epochs=args.epochs, episodes_done=slot + 1,
                           episodes_total=len(order), frames=frames, optimizer_steps=steps,
                           allocated_bytes=torch.mps.current_allocated_memory(),
                           driver_bytes=torch.mps.driver_allocated_memory())
                expected_frames = sum(r['frames'] for r in datasets[split])
                expected_steps = sum((r['frames'] + 127) // 128 for r in datasets[split]) if training else 0
                if frames != expected_frames or steps != expected_steps:
                    raise RuntimeError('Fixed exposure budget mismatch')
                metrics[split] = dict(mse=float(squared.sum() / (frames * 4)),
                    weighted_mse=float(np.dot(squared, args.action_weights) / (frames * 4)),
                    rmse_per_action=np.sqrt(squared / frames).tolist(), frames=frames,
                    optimizer_steps=steps, recovery_frames=recovered,
                    recovery_fraction=float(recovered / frames),
                    repeated_recovery_examples=repeated,
                    repeated_recovery_fraction=float(repeated / recovered) if recovered else 0.)
            guard()
            destination = args.output / f'epoch-{epoch:03d}.pt'
            temporary = destination.with_suffix('.tmp')
            saved = checkpoint(epoch); torch.save(saved, temporary); del saved
            temporary.replace(destination)
            mount_check()
            args.nas.mkdir(parents=True, exist_ok=True)
            mirror = args.nas / destination.name; partial = mirror.with_suffix('.partial')
            shutil.copyfile(destination, partial)
            checksum = digest(destination)
            if digest(partial) != checksum:
                raise RuntimeError('NAS checkpoint hash mismatch')
            partial.replace(mirror)
            record = dict(epoch=epoch, metrics=metrics, checkpoint_sha256=checksum,
                          nas_verified=True, new_swapouts=swapouts() - initial_swap)
            local_record = args.output / f'epoch-{epoch:03d}.json'
            atomic_json(local_record, record)
            shutil.copyfile(local_record, args.nas / local_record.name)
            if digest(local_record) != digest(args.nas / local_record.name):
                raise RuntimeError('NAS epoch record hash mismatch')
            print(json.dumps(record, allow_nan=False), flush=True)
            release_cache()
        status(stage='complete', epoch=args.epochs, epochs=args.epochs)
    except Exception as exc:
        status(stage='stopped', reason=str(exc))
        raise
    finally:
        lock.unlink(missing_ok=True)


if __name__ == '__main__':
    main()
