#!/usr/bin/env python3
"""Bounded MPS warm-start/resume acceptance using tiny actual-data mmap slices.

This creates smoke-only checkpoints, never starts a real training run, and never
loads whole RGB datasets into RAM. Full trainer identity/resume tests remain in
pytest; this gate exercises the actual model, device, rows, optimizer and NAS.
"""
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
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import torch


def digest(path):
    value = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            value.update(block)
    return value.hexdigest()


def sample_rows(dataset, count):
    """Read a tiny valid-row prefix and retain exact original row identities."""
    count = min(count, len(dataset))
    indices = np.arange(count, dtype=np.int64)
    arrays = dataset.batch(indices)
    base = dataset
    while hasattr(base, 'source_dataset'):
        if hasattr(base, '_source_indices'):
            indices = base._source_indices[indices]
        elif hasattr(base, 'indices'):
            indices = base.indices[indices]
        else:
            raise ValueError('Unknown dataset row mapping')
        base = base.source_dataset
    ends = np.cumsum([episode['n'] for episode in base.manifest['episodes']])
    identities = []
    for index in indices:
        episode_id = int(np.searchsorted(ends, index, side='right'))
        episode = base.manifest['episodes'][episode_id]
        row = int(index - (ends[episode_id - 1] if episode_id else 0))
        identities.append({'scene_id': episode['scene_id'], 'seed': episode['seed'], 'row': row,
                           'source_manifest_shard_hashes': episode['hashes']})
    return arrays, {'manifest': str(base.path.resolve()), 'manifest_sha256': digest(base.path),
                    'rows': identities, 'array_sha256': [hashlib.sha256(array.tobytes()).hexdigest() for array in arrays]}


def assert_trainability(model, blocks=3):
    expected = {name for name, _ in model.named_parameters() if name.startswith('head.') or (
        name.startswith('backbone.') and int(name.split('.')[1]) >= len(model.backbone) - blocks)}
    actual = {name for name, parameter in model.named_parameters() if parameter.requires_grad}
    if actual != expected or not any(name.startswith('backbone.') for name in actual):
        raise AssertionError('Expected head and exactly the last three feature blocks trainable')
    return sorted(actual)


def cpu_tree(value):
    if torch.is_tensor(value):
        return value.detach().cpu().clone()
    if isinstance(value, dict):
        return {key: cpu_tree(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return type(value)(cpu_tree(item) for item in value)
    return copy.deepcopy(value)


def assert_equal_tree(expected, actual, path='state'):
    if torch.is_tensor(expected):
        if not torch.equal(expected, actual.detach().cpu()):
            difference = float((expected - actual.detach().cpu()).abs().max())
            raise AssertionError(f'{path} differs after resume; max_abs={difference}')
    elif isinstance(expected, dict):
        if expected.keys() != actual.keys():
            raise AssertionError(f'{path} keys differ')
        for key in expected:
            assert_equal_tree(expected[key], actual[key], f'{path}.{key}')
    elif isinstance(expected, (tuple, list)):
        if len(expected) != len(actual):
            raise AssertionError(f'{path} lengths differ')
        for index, (left, right) in enumerate(zip(expected, actual)):
            assert_equal_tree(left, right, f'{path}[{index}]')
    elif expected != actual:
        raise AssertionError(f'{path} differs')



def assert_learning_updates(model, optimizer, baseline, *, expected_steps=2):
    """Reject a no-op optimizer and any frozen-parameter or buffer drift."""
    parameters = dict(model.named_parameters())
    state = model.state_dict()
    if state.keys() != baseline.keys():
        raise AssertionError('Model state keys differ from the initialization baseline')
    changed_head, changed_backbone = [], []
    frozen_count = 0
    for name, parameter in parameters.items():
        current = parameter.detach().cpu()
        if not torch.isfinite(current).all():
            raise AssertionError(f'Nonfinite parameter after updates: {name}')
        changed = not torch.equal(current, baseline[name])
        if not parameter.requires_grad:
            frozen_count += 1
            if changed:
                raise AssertionError(f'Frozen parameter changed: {name}')
        elif changed and name.startswith('head.'):
            changed_head.append(name)
        elif changed and name.startswith('backbone.'):
            changed_backbone.append(name)
    buffers = dict(model.named_buffers())
    for name, value in buffers.items():
        if not torch.equal(value.detach().cpu(), baseline[name]):
            raise AssertionError(f'Model buffer changed (including frozen BN statistics): {name}')
    if not changed_head:
        raise AssertionError('No trainable head tensor changed after optimizer updates')
    if not changed_backbone:
        raise AssertionError('No unfrozen backbone tensor changed after optimizer updates')
    trainable = {parameter for parameter in parameters.values() if parameter.requires_grad}
    if not optimizer.state or set(optimizer.state) != trainable:
        raise AssertionError('Adam state must exist for every trainable parameter and no frozen parameters')
    for name, parameter in parameters.items():
        if not parameter.requires_grad:
            continue
        adam = optimizer.state[parameter]
        step = adam.get('step')
        if not torch.is_tensor(step) or step.numel() != 1 or not torch.isfinite(step).all() or step.item() != expected_steps:
            raise AssertionError(f'Adam step must equal {expected_steps}: {name}')
        for key in ('exp_avg', 'exp_avg_sq'):
            moment = adam.get(key)
            if not torch.is_tensor(moment) or moment.shape != parameter.shape or not torch.isfinite(moment).all():
                raise AssertionError(f'Adam {key} must be finite with the parameter shape: {name}')
        if (adam['exp_avg_sq'] < 0).any():
            raise AssertionError(f'Adam second moment must be nonnegative: {name}')
    return {'changed_head_tensors': changed_head, 'changed_backbone_tensors': changed_backbone,
            'unchanged_frozen_parameter_tensors': frozen_count, 'unchanged_buffer_tensors': len(buffers),
            'adam_parameter_states': len(optimizer.state), 'adam_steps': expected_steps,
            'adam_moments_finite': True}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset-plan', required=True, type=Path)
    parser.add_argument('--init-checkpoint', required=True, type=Path)
    parser.add_argument('--expected-checkpoint-sha256', required=True)
    parser.add_argument('--run-dir', required=True, type=Path)
    parser.add_argument('--nas-root', required=True, type=Path)
    parser.add_argument('--samples-per-source', type=int, default=2)
    parser.add_argument('--max-seconds', type=float, default=180)
    parser.add_argument('--seed', type=int, default=17)
    parser.add_argument('--_worker', action='store_true', help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    if not 1 <= args.samples_per_source <= 8 or not math.isfinite(args.max_seconds) or not 30 <= args.max_seconds <= 600:
        parser.error('Samples/source must be 1..8; wall budget 30..600 seconds')
    if not args._worker:
        # A supervisor also bounds a stuck device operation or source-file read.
        command = [sys.executable, str(Path(__file__).resolve()), *(sys.argv[1:] if argv is None else argv), '--_worker']
        try:
            return subprocess.run(command, timeout=args.max_seconds + 10).returncode
        except subprocess.TimeoutExpired:
            print('MPS smoke exceeded its hard wall budget; worker terminated', file=sys.stderr)
            return 124
    if os.environ.get('PYTORCH_ENABLE_MPS_FALLBACK', '0').lower() not in ('0', 'false', ''):
        parser.error('Disable PYTORCH_ENABLE_MPS_FALLBACK; no CPU fallback is allowed')
    if not torch.backends.mps.is_available():
        parser.error('This acceptance gate requires Studio MPS')
    from drone_nav.training import atomic_save, mounted_nas
    from drone_nav.planner_training import MODEL_CONTRACT, atomic_json, validate_pair
    from drone_nav.mixed_data import load_plan, validate_sources, initialization_lineage, ValidExpertDataset
    from drone_nav.planner_data import PlannerDataset
    from drone_nav.data_selection import SelectedPlannerDataset
    from drone_nav.planner_model import MobileNetWaypointPlanner, load_planner_state
    from drone_nav.memory_guard import GIB, MemoryGuard
    from drone_nav.checkpoint_mirror import CheckpointMirror
    nas = mounted_nas(args.nas_root)
    run = args.run_dir.expanduser().resolve()
    if run.exists() or (nas / run.name).exists():
        parser.error('Smoke run and NAS run must both be new')
    started = time.monotonic()
    def budget():
        remaining = args.max_seconds - (time.monotonic() - started)
        if remaining <= 0:
            raise TimeoutError('MPS smoke wall budget exhausted')
        return remaining
    guard = MemoryGuard(reserve_bytes=8 * GIB, interval_seconds=1)
    guard.preflight(0, stage='bounded MPS smoke')
    plan, sources = load_plan(args.dataset_plan)
    if len(sources) != 2 or any(abs(source['weight'] - .5) > 1e-9 for source in sources):
        raise ValueError('Acceptance gate expects exactly two equally weighted old/new sources')
    pairs, _, _ = validate_sources(sources, validate_pair, check_hashes=False)
    budget()
    actual_sha = digest(args.init_checkpoint)
    if actual_sha != args.expected_checkpoint_sha256:
        raise ValueError('Initialization checkpoint SHA256 is not the selected best checkpoint')
    parent = torch.load(args.init_checkpoint, map_location='cpu', weights_only=False)
    if digest(args.init_checkpoint) != actual_sha or parent.get('model_contract') != MODEL_CONTRACT:
        raise ValueError('Checkpoint changed while loading or has an incompatible contract')
    if parent.get('epoch') != 98:
        raise ValueError('This gate requires the selected epoch-98 checkpoint')
    lineage = initialization_lineage(parent, args.init_checkpoint, plan, pairs, sources)
    batches, row_provenance = {}, {}
    for split, key in enumerate(('train_data', 'val_data')):
        slices = []
        provenance = {}
        for source, pair in zip(sources, pairs):
            budget()
            dataset = PlannerDataset(source[key])  # mmap only; no whole-dataset RGB reads.
            if any('expert_valid' in episode for episode in pair[split]['episodes']):
                dataset = ValidExpertDataset(dataset)
            dataset = SelectedPlannerDataset(dataset)
            arrays, audit = sample_rows(dataset, args.samples_per_source)
            if len(arrays[0]) != args.samples_per_source:
                raise ValueError('Too few valid samples in a source for balanced smoke')
            slices.append(arrays)
            provenance[source['name']] = audit
            del dataset
        batches[split] = tuple(torch.from_numpy(np.concatenate([item[column] for item in slices])).to('mps') for column in range(3))
        row_provenance[key] = provenance
    run.mkdir(parents=True)
    report = {'schema': 'planner-corrective-mps-smoke-v1', 'smoke_only': True, 'device': 'mps',
              'precision': 'fp32', 'initialized_checkpoint_sha256': actual_sha, 'parent_epoch': parent['epoch'],
              'rows': row_provenance, 'initialization': lineage, 'max_seconds': args.max_seconds,
              'cpu_fallback': False, 'manifest_payload_hashes_rechecked': False, 'dataset_residency': 'tiny-mmap-row-copy', 'status': 'running'}
    atomic_json(run / 'smoke-report.json', report)
    mirror = CheckpointMirror(run, nas, timeout_seconds=20, retry_seconds=1)
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    def fresh():
        budget()
        random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
        model = MobileNetWaypointPlanner(pretrained=False, fine_tune_blocks=3).to(device='mps', dtype=torch.float32)
        load_planner_state(model, parent)
        model.configure_phase(0, 0)
        trainable = assert_trainability(model)
        optimizer = torch.optim.AdamW([
            {'params': list(model.head.parameters()), 'lr': 1e-4, 'name': 'head'},
            {'params': list(model.backbone.parameters()), 'lr': 3e-5, 'name': 'backbone'}], weight_decay=1e-4)
        if optimizer.state:
            raise AssertionError('Warm-start inherited optimizer state')
        return model, optimizer, trainable
    losses = []
    def step(model, optimizer):
        budget(); guard.check(force=True, mps=torch.mps)
        model.train(); model.configure_phase(0, 0)
        images, states, targets = batches[0]
        optimizer.zero_grad(set_to_none=True)
        loss = torch.nn.functional.mse_loss(model(images, states).float(), targets.float())
        value = loss.item()
        if not math.isfinite(value):
            raise AssertionError('Nonfinite actual-data MPS forward loss')
        loss.backward()
        for name, parameter in model.named_parameters():
            if not parameter.requires_grad and parameter.grad is not None:
                raise AssertionError(f'Frozen parameter has gradient: {name}')
        norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True).item()
        optimizer.step(); torch.mps.synchronize()
        losses.append({'loss': value, 'gradient_norm': norm})
        budget(); guard.check(force=True, mps=torch.mps)
    def save(model, optimizer, updates):
        atomic_save({'schema': report['schema'], 'smoke_only': True, 'model_contract': MODEL_CONTRACT,
                     'model': model.state_dict(), 'optimizer': optimizer.state_dict(), 'updates': updates,
                     'initialization': lineage, 'rng_python': random.getstate(), 'rng_numpy': np.random.get_state(),
                     'rng_torch': torch.get_rng_state(), 'rng_mps': torch.mps.get_rng_state()}, run / 'latest.pt')
        mirror.enqueue(run / 'latest.pt', metadata=(run / 'smoke-report.json',))
    try:
        model, optimizer, trainable = fresh()
        baseline = cpu_tree(model.state_dict())
        step(model, optimizer); step(model, optimizer)
        uninterrupted_updates = assert_learning_updates(model, optimizer, baseline)
        expected_model, expected_optimizer = cpu_tree(model.state_dict()), cpu_tree(optimizer.state_dict())
        del model, optimizer
        torch.mps.empty_cache()
        model, optimizer, _ = fresh()
        step(model, optimizer)
        save(model, optimizer, 1)
        del model, optimizer
        torch.mps.empty_cache()
        checkpoint = torch.load(run / 'latest.pt', map_location='cpu', weights_only=False)
        model, optimizer, _ = fresh()
        load_planner_state(model, checkpoint)
        optimizer.load_state_dict(checkpoint['optimizer'])
        for state in optimizer.state.values():
            for key, value in state.items():
                if torch.is_tensor(value): state[key] = value.to('mps')
        random.setstate(checkpoint['rng_python']); np.random.set_state(checkpoint['rng_numpy'])
        torch.set_rng_state(checkpoint['rng_torch']); torch.mps.set_rng_state(checkpoint['rng_mps'])
        step(model, optimizer)
        assert_equal_tree(expected_model, model.state_dict(), 'model')
        assert_equal_tree(expected_optimizer, optimizer.state_dict(), 'optimizer')
        resumed_updates = assert_learning_updates(model, optimizer, baseline)
        model.eval()
        with torch.no_grad():
            images, states, targets = batches[1]
            validation_loss = torch.nn.functional.mse_loss(model(images, states).float(), targets.float()).item()
        if not math.isfinite(validation_loss): raise AssertionError('Nonfinite validation loss')
        report.update(status='verified_local', trainable_parameters=trainable, losses=losses,
                      validation_mse=validation_loss, exact_resume_model=True, exact_resume_optimizer=True,
                      optimizer_updates=2, learning_updates={'uninterrupted': uninterrupted_updates, 'resumed': resumed_updates},
                      memory=guard.report())
        atomic_json(run / 'smoke-report.json', report)
        save(model, optimizer, 2)
        report['nas_mirror'] = mirror.close(timeout_seconds=min(30, budget()))
        if report['nas_mirror']['pending']:
            raise RuntimeError('Local MPS proof passed; NAS mirror remains pending')
        # NAS reads happen in a bounded child, so hash verification cannot hang this gate.
        command = [sys.executable, '-c',
                   'import hashlib,json,sys;from pathlib import Path;p=Path(sys.argv[1]);'
                   'print(json.dumps({"latest.pt":hashlib.sha256((p/"latest.pt").read_bytes()).hexdigest()}))',
                   str(nas / run.name)]
        result = subprocess.run(command, check=True, capture_output=True, text=True, timeout=min(20, budget()))
        remote_hash = json.loads(result.stdout)['latest.pt']
        if remote_hash != digest(run / 'latest.pt'):
            raise AssertionError('NAS checkpoint SHA256 differs from local resumed checkpoint')
        report.update(status='passed', nas_checkpoint_sha256=remote_hash,
                      elapsed_seconds=time.monotonic() - started)
        atomic_json(run / 'smoke-report.json', report)
        print(json.dumps(report, allow_nan=False), flush=True)
        return 0
    except BaseException as error:
        report.update(status='failed', error=f'{type(error).__name__}: {error}',
                      elapsed_seconds=time.monotonic() - started)
        atomic_json(run / 'smoke-report.json', report)
        raise
    finally:
        mirror.close(timeout_seconds=1)


if __name__ == '__main__':
    raise SystemExit(main())
