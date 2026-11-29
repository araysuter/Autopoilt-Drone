"""Train one simulator-only Stella ablation from a pinned trained Stella checkpoint."""
from __future__ import annotations

import argparse
from collections import Counter, deque
from dataclasses import dataclass
import fcntl
import hashlib
from functools import partial
import json
import math
import os
from pathlib import Path
import random
from tempfile import NamedTemporaryFile
import time

import numpy as np
import torch

from . import dense_stella, simulator_goal_history, simulator_goal_velocity, simulator_gps
from .prepare_gps_dataset import CORRECTION_MANIFESTS, bind_records
from .levit_training import atomic_json, digest, swapouts
from .real_slam_cache import EpisodeCache
from .real_slam_data import DATA_CONTRACT, GOALHOLD_DATA_CONTRACT, signature
from .real_slam_model import MODEL_CONTRACTS, PARENT_SHA256, RealSlamPolicy, load_warmstart
from .real_slam_training import SOURCE_FILES, batches, episode_critical_mask, labeled_episodes, prepare
from .slam96_training import (balance_weights, checkpoint, finite_gradients, optimizer_for,
                              restore_checkpoint, set_epoch_lr, summarize, train_batch)
from .velocity_training import mirror_file, strict_mps, verified_nas_path

CONTRACT = 'catalog-stella-four-arm-expert-replay-tbptt-v1'
JOB_SCHEMA = 'stella-repair-full60-job-v1'
SYNC_TRAINER_SHA256 = 'd8a5d3f75b308152b0e293ba4c1f674e58ba84f2c26643518f3a8b3ef78d5539'
ARM_SOURCES = dict(control=(), jitter=('jitter',), recovery=('recovery',), combined=('jitter', 'recovery'))


def verify_parent(model, saved, manifests, catalog, camera, stella, mapper):
    identity = saved['identity']
    if (saved.get('trained') is not True or type(saved.get('epoch')) is not int or saved['epoch'] < 1
            or saved.get('metadata') != model.metadata() or identity.get('map_size') != model.map_size
            or identity.get('manifests') != manifests or identity.get('catalog_sha256') != catalog
            or identity.get('stella') != stella or identity.get('camera') != camera
            or identity.get('mapper_config') != mapper):
        raise ValueError('Parent must be trained with the matching Stella model, observations and original corpus')
    state = saved['model']
    for name, expected in model.state_dict().items():
        actual = state[name]
        if (actual.shape != expected.shape or actual.dtype != expected.dtype or not torch.isfinite(actual).all()
                or (name == 'state_scale' and not torch.equal(actual, expected))):
            raise ValueError(f'Invalid parent tensor {name}')
    model.load_state_dict(state, strict=True)


def extra_records(path, kind, routes, expected, guard, *, original_manifest_sha=None):
    from .catalog_collection import plan_record
    from .hold_collection import HOLD_CONFIG
    from .real_slam_corrections import SOURCE_FILES as collector_files, verify_correction_evidence

    before = digest(path)
    manifest = json.loads(path.read_bytes())
    required = dict(expected, schema='catalog-stella-policy-correction-v1', split='train', kind=kind,
                    status='complete', goal_hold=HOLD_CONFIG, simulator_only=True,
                    source_sha256={name: digest(Path(__file__).with_name(name)) for name in collector_files})
    if original_manifest_sha is not None:
        if before != CORRECTION_MANIFESTS[kind] or before != original_manifest_sha:
            raise ValueError('GPS conversion requires the pinned original correction manifest')
        # The pinned manifest authenticates the original collector source and policy identity.
        for key in ('source_sha256', 'parent_sha256', 'epoch', 'map_size'):
            required[key] = manifest[key]
    if any(manifest.get(k) != v for k, v in required.items()) or not manifest.get('episodes'):
        raise ValueError(f'Incomplete or incompatible {kind} manifest')
    training = {route['id']: route for route in routes if route['split'] == 'train'}
    plan = manifest['plan']
    planned = [r['route_id'] for r in plan]
    outcomes = [r['route_id'] for key in ('episodes', 'skipped', 'failures') for r in manifest[key]]
    if (len(planned) != len(set(planned)) or sorted(planned) != sorted(outcomes)
            or any(r not in training for r in planned) or plan != [plan_record(training[r]) for r in planned]):
        raise ValueError('Correction collection plan differs from reviewed training catalog or recorded outcomes')
    root = path.resolve().parent
    records = []
    seen = set()
    for row in manifest['episodes']:
        guard()
        route = training.get(row['route_id'])
        if (not route or row['parent_sha256'] != required['parent_sha256'] or row['directory'] != route['id']
                or any(row.get(k) != v for k, v in plan_record(route).items())
                or row.get('kind') != kind or row.get('physics_qualified') is not True
                or type(row.get('n')) is not int or not 0 < row['n'] <= 3000
                or type(row.get('takeover_step')) is not int
                or not 0 <= row['takeover_step'] < row['n']
                or (row['takeover_step'] == 0) != (kind == 'jitter')):
            raise ValueError('Invalid training-only expert intervention')
        directory = (root / row['directory']).resolve()
        record = dict(row, source=kind, scenario=route['scenario'], disturbed_launch=kind == 'jitter')
        for filename, path_key, sig_key, sha_key in [('data', 'path', 'signature', 'sha256'),
                                                      ('qa', 'qa_path', 'qa_signature', 'qa_sha256')]:
            file = (directory / f'{filename}.npz').resolve()
            if not file.is_relative_to(root) or file in seen:
                raise ValueError(f'Duplicate or escaping data path {file}')
            seen.add(file)
            sig = signature(file)
            if digest(file) != row[sha_key] or signature(file) != sig:
                raise ValueError(f'Changed {kind} artifact {file}')
            record.update({path_key: file, sig_key: sig})
        with np.load(record['path'], allow_pickle=False) as data:
            mask = data['expert_mask']
            if mask.dtype != np.bool_ or not np.array_equal(mask, np.arange(row['n']) >= row['takeover_step']):
                raise ValueError('Expert-label mask differs from recorded intervention')
        verify_correction_evidence(record, route)
        records.append(record)
    if digest(path) != before:
        raise ValueError('Correction manifest changed while reading')
    return records, before


@dataclass(frozen=True)
class Span:
    record: dict
    start: int
    stop: int


def epoch_plan(sources, arm, seed, batch_size, *, smoke_frames=None, cap_correction_replay=False):
    """Match labeled frame counts and update counts, allowing only training-route replay."""
    total = sum(r['n'] for r in sources['original'])
    if smoke_frames is not None:
        if smoke_frames > total:
            raise ValueError('Smoke budget exceeds a training epoch')
        total = smoke_frames
    quotas = {kind: total // 4 for kind in ARM_SOURCES[arm]}
    if cap_correction_replay:
        # Allocate unused correction slots to independent demonstrations. Each correction
        # suffix can contribute at most once, including spans split between batch lanes.
        for kind, quota in quotas.items():
            available = sum(row['n'] - row['takeover_step'] for row in sources[kind])
            quotas[kind] = min(quota, available)
    quotas['original'] = total - sum(quotas.values())
    spans = []
    for name, quota in quotas.items():
        if quota < 1 or not sources[name]:
            raise ValueError('Each selected training source needs labeled controls')
        rng = random.Random(f'{seed}/{name}')
        while quota:
            cycle = list(sources[name])
            rng.shuffle(cycle)
            for record in cycle:
                start = record.get('takeover_step', 0)
                size = min(quota, record['n'] - start)
                if size <= 0:
                    raise ValueError('Training record has no valid labels')
                if smoke_frames is None and size < record['n'] - start:
                    start = rng.randint(start, record['n'] - size)
                spans.append(Span(record, start, start + size))
                quota -= size
                if not quota:
                    break
    random.Random(seed).shuffle(spans)
    source = deque(spans)
    lanes = []
    for i in range(batch_size):
        remaining = total // batch_size + int(i < total % batch_size)
        lane = deque()
        while remaining:
            span = source.popleft()
            stop = min(span.stop, span.start + remaining)
            lane.append(Span(span.record, span.start, stop))
            remaining -= stop - span.start
            if stop < span.stop:
                source.appendleft(Span(span.record, stop, span.stop))
        lanes.append(lane)
    return lanes, quotas


class FlightStream:
    """Keep a separate recurrent history for each lane. Replay every preceding observation."""
    def __init__(self, spans):
        self.spans = spans
        self.span = self.episode = self.hidden = None
        self.position = 0

    def get(self, cache, model, chunk, device, guard):
        if self.span is not None:
            return True
        if not self.spans:
            return False
        self.span = self.spans.popleft()
        self.episode = cache.get(self.span.record)
        self.episode['critical'] = episode_critical_mask(self.episode, self.span.record)
        self.position = self.span.start
        self.hidden = model.initial_state(1)
        with torch.no_grad():
            for i in range(0, self.position, chunk):
                guard()
                inputs = [self.episode[k][None, i:min(self.position, i + chunk)].to(device)
                          for k in ('images', 'state', 'maps')]
                _, self.hidden = model.sequence(*inputs, hidden=self.hidden)
        return True

    def advance(self, size, hidden):
        self.position += size
        self.hidden = hidden.detach()
        if self.position == self.span.stop:
            self.span = self.episode = self.hidden = None


def empty_totals():
    return dict(squared=np.zeros(3), critical_squared=np.zeros(3), frames=0,
                critical_frames=0, weighted_sum=0., updates=0)


def run_epoch(model, optimizer, cache, lanes, chunk, probability, *, guard, progress,
              limit=None, device='mps'):
    streams = [FlightStream(lane) for lane in lanes]
    remaining = [sum(s.stop - s.start for s in lane) for lane in lanes]
    budget = sum(remaining)
    totals = empty_totals()
    used = Counter()
    on_policy_frames = 0
    model.train()
    while any(remaining) and (limit is None or totals['updates'] < limit):
        guard()
        needed = [min(chunk, n) for n in remaining]
        valid = sum(needed)
        remaining = [n - k for n, k in zip(remaining, needed, strict=True)]
        optimizer.zero_grad(set_to_none=True)
        while any(needed):
            guard()
            active = [i for i, k in enumerate(needed) if k]
            pieces = []
            for i in active:
                stream = streams[i]
                if not stream.get(cache, model, chunk, device, guard):
                    raise RuntimeError('Training lane ended before its registered frame budget')
                size = min(needed[i], stream.span.stop - stream.position)
                pieces.append({k: stream.episode[k][stream.position:stream.position + size]
                               for k in ('images', 'state', 'maps', 'actions', 'critical')})
                used[stream.span.record.get('source', 'original')] += size
                if stream.span.record.get('improved_correction'):
                    on_policy_frames += size
                needed[i] -= size
            # Group by actual length to avoid padding a continuing GRU stream or
            # recomputing stochastic activations at boundaries between flights.
            lengths = [len(piece['actions']) for piece in pieces]
            for steps in sorted(set(lengths)):
                group = [j for j, size in enumerate(lengths) if size == steps]
                tensors = {k: torch.stack([pieces[j][k] for j in group]).to(device) for k in pieces[0]}
                hidden = torch.cat([streams[active[j]].hidden for j in group])
                prediction, candidate = model.sequence(tensors['images'], tensors['state'], tensors['maps'], hidden=hidden)
                errors = (prediction - tensors['actions']).square()
                critical = tensors['critical']
                weighted = (errors * balance_weights(critical, probability)[:, :, None]).sum()
                loss = weighted / (3 * valid)
                if not torch.isfinite(loss):
                    raise RuntimeError('Nonfinite expert loss')
                loss.backward()
                totals['squared'] += errors.detach().sum((0, 1)).cpu().numpy()
                totals['critical_squared'] += (errors.detach() * critical[:, :, None]).sum((0, 1)).cpu().numpy()
                totals['critical_frames'] += int(critical.sum().item())
                totals['weighted_sum'] += weighted.item()
                for k, j in enumerate(group):
                    streams[active[j]].advance(steps, candidate[k:k+1])
        finite_gradients(model)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
        optimizer.step()
        totals['frames'] += valid
        totals['updates'] += 1
        progress(totals, budget)
    optimizer.zero_grad(set_to_none=True)
    metrics = dict(summarize(totals), frames_by_source=dict(used))
    if on_policy_frames:
        metrics['on_policy_recovery_frames'] = on_policy_frames
    return metrics


def validate(model, cache, records, batch_size, chunk, probability, workers, guard, progress):
    model.eval()
    totals = empty_totals()
    order = batches(records, batch_size)
    stream = (cache.iter_batches(order, workers=workers, max_pending=workers) if workers
              else ([cache.get(record) for record in group] for group in order))
    budget = sum(r['n'] for r in records)
    for group, episodes in zip(order, stream, strict=True):
        value = train_batch(model, None, labeled_episodes(episodes, group), chunk_size=chunk,
                            critical_probability=probability, training=False, map_dtype=torch.uint8, guard=guard)
        for key in totals:
            totals[key] += value[key]
        progress(totals, budget)
    return summarize(totals)


def evaluate_epoch(model, routes, root, latest, *, camera, stella, mapper, factory, guard, mirror, verify_result=None,
                   physical_selection=False):
    from .real_slam_evaluation import REGISTRATION, evaluate
    from .repair_evaluation_metrics import selection_metrics

    options = {}
    if physical_selection:
        from .physical_selection import SCHEMA, metrics
        options['selection_policy'] = SCHEMA
    epoch = latest['epoch']
    checksum = latest['checkpoint_sha256']
    prior = None
    most_rows = 0
    attempt = 0
    while True:
        suffix = '' if attempt == 0 else f'-retry-{attempt:03d}'
        path = root / f'evaluation-{epoch:03d}{suffix}.json'
        if not path.exists():
            evaluate(model, routes, path, checksum, epoch, slam_factory=factory, slam_size=camera['width'],
                     mapper_config=mapper, guard=guard, resume_from=prior, engine_identity=stella, **options)
            result = json.loads(path.read_bytes())
            break
        previous = json.loads(path.read_bytes() or b'{}')
        same = dict(epoch=epoch, checkpoint_sha256=checksum, registration=REGISTRATION, engine_identity=stella,
                    mapper_config=mapper, map_size=model.map_size, model_contract=latest['model_contract'], **options)
        if all(previous.get(k) == v for k, v in same.items()):
            if previous.get('complete') is True:
                result = previous
                break
            rows = previous.get('flights', [])
            if len(rows) > most_rows:
                prior, most_rows = path, len(rows)
        attempt += 1
    if verify_result is not None:
        verify_result(result)
    mirror(path)
    if physical_selection:
        ranking = metrics(result, routes)
    else:
        ranking = selection_metrics(result)
    selected = {**latest, **ranking, 'evaluation_path': str(path), 'score': result['score']}
    selection_path = root / f'selection-{epoch:03d}.json'
    atomic_json(selection_path, selected)
    mirror(selection_path)
    publish_best_flight(root, selected)


def publish_best_flight(root, selected):
    # Workers can complete different epochs out of order. Reconcile the mutable
    # pointer under a per-arm lock and retain the earliest epoch at equal rank.
    best = root / 'best-flight.json'
    with (root / 'selection.lock').open('a+') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        incumbent = json.loads(best.read_bytes()) if best.exists() else None
        def rank(item):
            return (item['selection_key'], -item['epoch'])
        if incumbent is None or rank(selected) > rank(incumbent):
            atomic_json(best, selected)


def publish_evaluation_job(root, latest, identity, args, nas):
    """Publish a fully formed immutable job for the completed local checkpoint."""
    from .real_slam_evaluation import REGISTRATION

    from .real_slam_async_flights import evaluation_slot

    epoch = latest['epoch']
    if not evaluation_slot(epoch, identity.get('total_epochs', 50)):
        raise ValueError('Only registered fifth epochs can queue a Full60')
    path = root / f'epoch-{epoch:03d}.pt'
    receipt_path = path.with_suffix('.json')
    disk_identity = root / 'identity.json'
    if Path(latest['path']).resolve() != path or not path.is_file():
        raise ValueError('Evaluation job checkpoint must be the published epoch in this run')
    receipt = json.loads(receipt_path.read_bytes())
    fields = ('arm', 'epoch', 'checkpoint_sha256', 'map_size', 'model_contract',
              'trainer_contract', 'dataset_contract', 'parent_sha256')
    if (any(receipt.get(key) != latest[key] for key in fields)
            or json.loads(disk_identity.read_bytes()) != identity
            or any(identity.get(key) != latest[key] for key in fields if key not in ('epoch', 'checkpoint_sha256'))
            or identity.get('evaluation_job_schema') != JOB_SCHEMA):
        raise ValueError('Evaluation job identity differs from finalized checkpoint receipt')
    job = dict(latest, path=str(path), schema=JOB_SCHEMA, registration=REGISTRATION,
               run_root=str(root), identity_sha256=digest(disk_identity), receipt_sha256=digest(receipt_path),
               catalog=str(args.catalog.resolve()), data=str(args.data.resolve()), bridge=str(args.bridge.resolve()),
               vocabulary=str(args.vocabulary.resolve()), nas=str(nas) if nas else None,
               catalog_sha256=identity['catalog_sha256'], train_manifest_sha256=identity['manifests']['train'],
               camera=identity['camera'], stella=identity['stella'], mapper_config=identity['mapper_config'])
    if getattr(args, 'dense_maps', None) is not None:
        job['dense_maps_path'] = str(args.dense_maps.resolve())
    directory = root / 'evaluation-jobs'
    directory.mkdir(exist_ok=True)
    destination = directory / f'epoch-{epoch:03d}.json'
    # The worker only scans final JSON names. Hard linking publishes atomically and
    # cannot replace a job already observed by a worker, even after a trainer retry.
    with NamedTemporaryFile(mode='w', dir=directory, prefix='.job-', delete=False) as handle:
        temp = Path(handle.name)
        try:
            json.dump(job, handle, indent=2, allow_nan=False)
            handle.flush()
            os.fsync(handle.fileno())
            try:
                os.link(temp, destination)
            except FileExistsError:
                if json.loads(destination.read_bytes()) != job:
                    raise ValueError(f'Conflicting immutable evaluation job for epoch {epoch}') from None
        finally:
            temp.unlink(missing_ok=True)
    return destination


def reconcile_evaluation_jobs(root, through_epoch, base, identity, args, nas):
    """Recover historical queue entries on resume without rehashing intact checkpoints."""
    for epoch in range(5, through_epoch + 1, 5):
        checkpoint_path = root / f'epoch-{epoch:03d}.pt'
        receipt = json.loads(checkpoint_path.with_suffix('.json').read_bytes())
        job_path = root / 'evaluation-jobs' / f'epoch-{epoch:03d}.json'
        if not job_path.exists() and digest(checkpoint_path) != receipt['checkpoint_sha256']:
            raise ValueError(f'Cannot recover job for changed checkpoint at epoch {epoch}')
        latest = dict(base, epoch=epoch, checkpoint_sha256=receipt['checkpoint_sha256'], path=str(checkpoint_path))
        publish_evaluation_job(root, latest, identity, args, nas)


def compatible_run_identity(previous, current):
    """Allow the previous synchronous trainer when its complete learning recipe is identical."""
    if previous == current:
        return previous
    name = Path(__file__).name
    if ('evaluation_execution' not in current and 'evaluation_execution' not in previous
            and previous.get('source_sha256', {}).get(name) == SYNC_TRAINER_SHA256):
        original_sources = dict(current['source_sha256'], **{name: SYNC_TRAINER_SHA256})
        if previous == dict(current, source_sha256=original_sources):
            return previous
    raise ValueError('Existing source, inputs or optimization recipe differ')


def run(args):
    from .catalog_collection import camera_metadata, load_catalog
    from .catalog_replay import LOSS_RECOVERY_CONFIG, make_replay_slam
    from .real_slam_goalhold_data import HOLD_SOURCE_FILES

    strict_mps()
    torch.mps.set_per_process_memory_fraction(.35)
    root = args.output.resolve()
    if root.is_relative_to(Path('/Volumes')):
        raise ValueError('Active training must be local')
    nas = verified_nas_path(args.nas) if args.nas else None
    root.mkdir(parents=True, exist_ok=True)
    lock_path = root / 'run.lock'
    with lock_path.open('a+') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        prior_path = root / 'status.json'
        prior_status = json.loads(prior_path.read_bytes()) if prior_path.exists() else {}
        existing = set(root.iterdir()) - {lock_path}
        # A process interrupted before its first durable epoch can deterministically
        # restart in place. An explicit resume always requires its own latest checkpoint.
        if not args.resume and existing:
            if not args.restart_before_first_epoch or list(root.glob('epoch-*.pt')):
                raise ValueError('Fresh run requires empty output or explicit pre-epoch restart')
            if prior_status.get('stage') in ('complete', 'smoke_complete'):
                raise ValueError('Preserve completed run')
        gps = args.dataset_contract == simulator_gps.DATA_CONTRACT
        if args.goal_history:
            contracts = simulator_goal_history.MODEL_CONTRACTS
            trainer_contract = 'stella-sim-gps-goal-history-v7'
            observation_contract = simulator_goal_history.DATA_CONTRACT
        elif args.goal_velocity:
            contracts = simulator_goal_velocity.MODEL_CONTRACTS
            trainer_contract = 'stella-sim-gps-signed-velocity-v6'
            observation_contract = simulator_goal_velocity.DATA_CONTRACT
        else:
            contracts = simulator_gps.MODEL_CONTRACTS if gps else MODEL_CONTRACTS
            trainer_contract = 'stella-sim-gps-expert-replay-v5' if gps else CONTRACT
            observation_contract = args.dataset_contract
        dense = getattr(args, 'dense_maps', None) is not None
        if dense:
            if not args.goal_velocity or args.map_size != 96:
                raise ValueError('Dense maps require the signed goal velocity policy at 96 pixels')
            contracts = {96: dense_stella.HISTORY_MODEL_CONTRACT if args.goal_history else dense_stella.MODEL_CONTRACT}
            trainer_contract = dense_stella.HISTORY_TRAINER_CONTRACT if args.goal_history else dense_stella.TRAINER_CONTRACT
            observation_contract = dense_stella.HISTORY_DATA_CONTRACT if args.goal_history else dense_stella.DATA_CONTRACT
        base = dict(arm=args.arm, map_size=args.map_size, model_contract=contracts[args.map_size],
                    trainer_contract=trainer_contract, dataset_contract=observation_contract,
                    parent_sha256=args.parent_sha256)
        if existing and any(prior_status.get(k) != v for k, v in base.items()):
            raise ValueError('Previous run differs from requested arm or parent')
        execution = {'evaluation_execution': 'asynchronous_checkpoint_jobs'} if args.async_evaluations else {}
        if existing and prior_status.get('evaluation_execution') != execution.get('evaluation_execution'):
            raise ValueError('Use separate runs for synchronous and asynchronous evaluation')
        started = time.monotonic()
        cumulative = prior_status.get('cumulative_wall_seconds', 0.) if existing else 0.
        epoch_done = 0
        swaps = swapouts()

        def elapsed():
            return cumulative + time.monotonic() - started

        def guard():
            if args.wall_seconds and elapsed() >= args.wall_seconds:
                raise RuntimeError('Cumulative wall time reached')

        def status(stage, **fields):
            atomic_json(prior_path, dict(base, stage=stage, run_id=root.name, device='mps', simulator_only=True,
                        last_complete_epoch=epoch_done, epochs=args.epochs, cumulative_wall_seconds=elapsed(), **execution,
                        updated=time.time(), host_new_swapouts=swapouts() - swaps, **fields))

        def mirror(path):
            if nas:
                mirror_file(path, nas)

        def finalize(path, receipt):
            nonlocal epoch_done
            if digest(path) != receipt['checkpoint_sha256']:
                raise ValueError('Epoch checkpoint digest mismatch')
            mirror(path)
            receipt_path = path.with_suffix('.json')
            if not receipt_path.exists():
                path.with_suffix('.pending.json').replace(receipt_path)
            mirror(receipt_path)
            epoch_done = receipt['epoch']
            latest = dict(base, epoch=epoch_done, checkpoint_sha256=receipt['checkpoint_sha256'], path=str(path))
            atomic_json(root / 'latest.json', latest)
            best = root / 'best-validation.json'
            mse = receipt['metrics']['validation']['mse']
            if not best.exists() or mse < json.loads(best.read_bytes())['mse']:
                atomic_json(best, dict(latest, mse=mse))
            return latest

        try:
            status('preparing')
            torch.manual_seed(args.seed)
            np.random.seed(args.seed)
            random.seed(args.seed)
            torch.set_num_threads(4)
            if digest(args.parent) != args.parent_sha256:
                raise ValueError('Pinned parent checkpoint SHA-256 differs')
            catalog_sha, routes = load_catalog(args.catalog)
            if Counter(r['split'] for r in routes) != dict(train=203, validation=140, development=20):
                raise ValueError('Require the complete disjoint reviewed catalog')
            stella = dict(bridge_sha256=digest(args.bridge), vocabulary_sha256=digest(args.vocabulary))
            train_manifest = json.loads((args.data / 'train' / 'manifest.json').read_bytes())
            width = train_manifest['camera']['width']
            if type(width) is not int or not 224 <= width <= 640:
                raise ValueError('Invalid Stella camera width')
            camera = camera_metadata(width)
            mapper = LOSS_RECOVERY_CONFIG
            if dense:
                from .dense_stella_data import read_identity
                dense_receipt = read_identity(args.dense_maps)
                if (dense_receipt['profile'] != dense_stella.DENSE_CONFIG or dense_receipt['stella'] != stella
                        or dense_receipt['catalog_sha256'] != catalog_sha):
                    raise ValueError('Dense bank camera mapper, engine or catalogue differs')
            if gps:
                index_bytes = (args.gps_dataset/'index.json').read_bytes()
                gps_index_hash = hashlib.sha256(index_bytes).hexdigest()
                args.gps_index = json.loads(index_bytes)
                if (args.gps_index['contract'] != simulator_gps.DATA_CONTRACT
                        or args.gps_index['sensor'] != simulator_gps.identity()
                        or args.gps_index['catalog_sha256'] != catalog_sha):
                    raise ValueError('GPS data and runtime contract differ')
            records, manifests, probability, coverage = prepare(args, routes, catalog_sha, stella, camera, mapper, guard)
            if gps:
                model = RealSlamPolicy(map_size=args.map_size, gps_goal=True, goal_velocity=args.goal_velocity, goal_history=args.goal_history, dense_maps=dense)
            else:
                model = RealSlamPolicy(map_size=args.map_size)
            saved_parent = torch.load(args.parent, map_location='cpu', weights_only=False)
            if gps:
                if args.parent_sha256 != PARENT_SHA256:
                    raise ValueError('GPS warm start requires the pinned 60.25 checkpoint')
                if getattr(args, 'fresh_map_encoder', False):
                    from .improved_campaign_recipe import initialize_policy
                    initialize_policy(model, saved_parent, fresh_map_encoder=True)
                else:
                    load_warmstart(model, saved_parent)
            else:
                verify_parent(model, saved_parent, manifests, catalog_sha, camera, stella, mapper)
            parent_epoch = saved_parent['epoch']
            del saved_parent
            sources = {'original': records['train']}
            extra_hashes = {}
            expected = dict(parent_sha256=args.parent_sha256, catalog_sha256=catalog_sha, map_size=args.map_size,
                            train_manifest_sha256=manifests['train'], epoch=parent_epoch, camera=camera, stella=stella, mapper_config=mapper)
            for kind in ARM_SOURCES[args.arm]:
                sources[kind], extra_hashes[kind] = extra_records(
                    getattr(args, f'{kind}_manifest'), kind, routes, expected, guard,
                    **({'original_manifest_sha': args.gps_index['sources'][kind]['manifest_sha256']} if gps else {}))
                if gps:
                    bind_records(args.gps_dataset, args.gps_index, kind, sources[kind], extra_hashes[kind])
                    if args.goal_velocity:
                        simulator_goal_velocity.bind_velocity_records(sources[kind])
                    if args.goal_history:
                        simulator_goal_history.bind_history_records(sources[kind])
                if dense:
                    dense_stella.bind_records(args.dense_maps, kind, sources[kind], extra_hashes[kind])
            if getattr(args, 'improved_corrections', None):
                from .improved_campaign_recipe import correction_records
                improved, extra_hashes['on_policy_recovery'] = correction_records(
                    args.improved_corrections, args.parent_sha256, stella, routes)
                if extra_hashes['on_policy_recovery'] != args.improved_corrections_sha256:
                    raise ValueError('Training correction manifest differs from the pinned recipe')
                sources['recovery'].extend(improved)
            if dense:
                mapper = dense_stella.DENSE_CONFIG
                if read_identity(args.dense_maps) != dense_receipt:
                    raise ValueError('Dense map receipts changed during dataset preparation')
            all_records = [r for source in sources.values() for r in source] + records['validation']
            cache = EpisodeCache(all_records, map_size=args.map_size, budget_bytes=int(args.episode_cache_gib * 1024**3))
            module = Path(__file__).parent
            files = list(SOURCE_FILES) + [Path(__file__).name, 'repair_evaluation_metrics.py', 'repair_train_monitor.py',
                                          'real_slam_train_probe.py']
            if getattr(args, 'fresh_map_encoder', False):
                files.append('improved_campaign_recipe.py')
            if getattr(args, 'improved_corrections', None):
                files.append('improved_correction_data.py')
            if gps:
                files.extend(('simulator_gps.py', 'prepare_gps_dataset.py'))
            if dense:
                files.extend(dense_stella.SOURCE_FILES)
            if args.goal_velocity:
                files.append('simulator_goal_velocity.py')
            if args.goal_history:
                files.append('simulator_goal_history.py')
            if gps or args.dataset_contract == GOALHOLD_DATA_CONTRACT:
                files.extend((*HOLD_SOURCE_FILES, 'real_slam_goalhold_data.py'))
            if args.async_evaluations:
                files.append('real_slam_async_flights.py')
            if getattr(args, 'publication_baseline', None):
                files.append('physical_selection.py')
            if ARM_SOURCES[args.arm]:
                files.append('real_slam_corrections.py')
            identity = dict(base, manifests=manifests, extra_manifests=extra_hashes, catalog_sha256=catalog_sha,
                            camera=camera, stella=stella, mapper_config=mapper, seed=args.seed, parent_epoch=parent_epoch,
                            parent_weight_transfer='all model tensors; fresh AdamW and seeded RNG',
                            source_sha256={name: digest(module / name) for name in files},
                            batch_size=args.batch_size, initial_batch_epochs=args.initial_batch_epochs,
                            chunk_size=args.chunk_size, total_epochs=args.total_epochs, evaluation_every=5,
                            critical_probability=probability, critical_balance_basis='original training controls',
                            supervised_frames_per_epoch=sum(r['n'] for r in records['train']),
                            source_recipe='one quarter of original frame budget per active additional source',
                            smoke_steps=args.smoke_steps)
            if args.cap_correction_replay:
                identity['source_recipe'] = 'one pass maximum per correction suffix; remaining budget uses original flights'
            if args.async_evaluations:
                identity.update(**execution, evaluation_job_schema=JOB_SCHEMA)
            if gps:
                identity.update(goal_sensor=simulator_gps.identity(), gps_index_sha256=gps_index_hash,
                                parent_weight_transfer='60.25 weights; GPS state normalization; fresh optimizer')
            if args.goal_velocity:
                identity.update(goal_velocity_sensor=simulator_goal_velocity.identity(),
                                base_dataset_contract=simulator_gps.DATA_CONTRACT,
                                parent_weight_transfer='60.25 weights; two new velocity inputs start with zero influence')
            if dense:
                identity['dense_maps'] = dense_receipt
            if args.goal_history:
                identity.update(goal_history_sensor=simulator_goal_history.identity(),
                                parent_weight_transfer='60.25 weights; two velocity and four history inputs start with zero influence')
            if getattr(args, 'publication_baseline', None):
                from .physical_selection import reference_identity, reference_metrics
                identity['publication_baseline'] = reference_identity(args.publication_baseline)
                reference_metrics(args.publication_baseline, routes, identity)
            if getattr(args, 'fresh_map_encoder', False):
                identity.update(optimization_recipe='dense19-fresh-map-full-finetune-v1',
                                parent_weight_transfer='seeded fresh map encoder; signed velocity and history start at zero; '
                                                       'all other learned tensors transferred; all layers trainable from epoch 1')
            identity_path = root / 'identity.json'
            if identity_path.exists():
                identity = compatible_run_identity(json.loads(identity_path.read_bytes()), identity)
            atomic_json(identity_path, identity)
            mirror(identity_path)
            coverage.update({name: dict(episodes=len(rows), available_expert_frames=sum(
                r['n'] - r['takeover_step'] for r in rows)) for name, rows in sources.items() if name != 'original'})
            if getattr(args, 'improved_corrections', None):
                coverage['on_policy_recovery'] = dict(
                    episodes=len(improved), recorded_controls=sum(row['n'] for row in improved),
                    supervised_controls=sum(row['n'] - row['takeover_step'] for row in improved),
                    supervision='expert queried at learner-executed states; prefix used for hidden state only',
                    manifest_sha256=extra_hashes['on_policy_recovery'])
            if dense:
                # Historical per-scenario metrics describe the archived collector.
                # Record tracking coverage for the maps actually supplied to this policy.
                dense_index = json.loads((args.dense_maps / 'index.json').read_bytes())
                coverage['policy_map_tracking'] = {
                    kind: dict(episodes=len(rows), controls=sum(r['identity']['n'] for r in rows.values()),
                               tracked_controls=sum(r['tracked'] for r in rows.values()),
                               over_50ms_wall_clock=sum(r['completion_over_period'] for r in rows.values()))
                    for kind, rows in dense_index['episodes'].items()}
            atomic_json(root / 'dataset-coverage.json', coverage)
            mirror(root / 'dataset-coverage.json')
            model.to('mps')
            optimizer = optimizer_for(model)
            factory = partial(dense_stella.make_profile_slam if dense else make_replay_slam, bridge=args.bridge, vocabulary=args.vocabulary, mapper_config=mapper)

            def evaluate_latest(latest):
                if latest['epoch'] % 5 == 0:
                    if args.async_evaluations:
                        publish_evaluation_job(root, latest, identity, args, nas)
                        return
                    status('evaluation', epoch=latest['epoch'])
                    evaluate_epoch(model, routes, root, latest, camera=camera, stella=stella, mapper=mapper,
                                   factory=factory, guard=guard, mirror=mirror)
                    from .repair_train_monitor import evaluate_training_starts
                    status('training_start_evaluation', epoch=latest['epoch'])
                    evaluate_training_starts(model, args=args, epoch=latest['epoch'],
                                             checkpoint_sha256=latest['checkpoint_sha256'], guard=guard)
                    mirror(root / f"train-flights-{latest['epoch']:03d}.json")

            if args.resume:
                paths = sorted(root.glob('epoch-*.pt'))
                if not paths or paths[-1].resolve() != args.resume.resolve():
                    raise ValueError('Resume requires latest local checkpoint')
                receipt_path = args.resume.with_suffix('.json')
                if not receipt_path.exists():
                    receipt_path = args.resume.with_suffix('.pending.json')
                receipt = json.loads(receipt_path.read_bytes())
                if digest(args.resume) != receipt['checkpoint_sha256'] or any(receipt[k] != v for k, v in base.items()):
                    raise ValueError('Resume receipt differs from requested checkpoint')
                saved = torch.load(args.resume, map_location='cpu', weights_only=False)
                restore_checkpoint(saved, model, optimizer, identity)
                if saved['epoch'] != receipt['epoch'] or saved['epoch'] > args.epochs:
                    raise ValueError('Resume epoch differs from receipt or request')
                cumulative = max(cumulative, saved['cumulative_wall_seconds'], receipt['cumulative_wall_seconds'])
                del saved
                resumed = finalize(args.resume, receipt)
                if args.async_evaluations:
                    reconcile_evaluation_jobs(root, resumed['epoch'], base, identity, args, nas)
                else:
                    evaluate_latest(resumed)
            for epoch in range(epoch_done + 1, args.epochs + 1):
                guard()
                batch_size = 2 if epoch <= args.initial_batch_epochs else args.batch_size
                set_epoch_lr(optimizer, epoch, args.total_epochs)
                smoke_frames = args.smoke_steps * batch_size * args.chunk_size if args.smoke_steps else None
                lanes, quotas = epoch_plan(sources, args.arm, args.seed + epoch, batch_size, smoke_frames=smoke_frames,
                                           cap_correction_replay=args.cap_correction_replay)
                last_status = 0.

                def progress(split, split_start, totals, budget):
                    nonlocal last_status
                    now = time.monotonic()
                    if now - last_status >= 5 or totals['frames'] == budget:
                        status(split, epoch=epoch, frames=totals['frames'], frames_total=budget, batch_size=batch_size,
                               optimizer_steps=totals['updates'], samples_per_second=totals['frames'] / (now - split_start))
                        last_status = now

                status('train', epoch=epoch)
                torch.mps.synchronize()
                if args.smoke_barrier_dir is not None:
                    barrier = args.smoke_barrier_dir.resolve(strict=True)
                    status('smoke_ready', epoch=epoch)
                    atomic_json(barrier / f'{args.arm}.ready', dict(base, pid=os.getpid()))
                    while not (barrier / 'release').exists():
                        guard()
                        time.sleep(.1)
                    status('train', epoch=epoch)
                train_wall = time.time()
                train_start = time.monotonic()
                train = run_epoch(model, optimizer, cache, lanes, args.chunk_size, probability, guard=guard,
                                  progress=partial(progress, 'train', train_start), limit=args.smoke_steps)
                torch.mps.synchronize()
                if train['frames_by_source'] != quotas:
                    raise RuntimeError('Training violated its registered source quotas')
                if args.smoke_steps:
                    if train['optimizer_steps'] != args.smoke_steps:
                        raise ValueError('Requested smoke run exceeds available optimizer updates')
                    smoke = dict(base, device='mps', completed_updates=train['optimizer_steps'],
                                 supervised_frames=train['frames'], weighted_mse=train['weighted_mse'],
                                 training_started_unix=train_wall, training_finished_unix=time.time(),
                                 elapsed_seconds=time.monotonic() - train_start, frames_by_source=train['frames_by_source'],
                                 mps_driver_bytes_at_finish=torch.mps.driver_allocated_memory(),
                                 host_new_swapouts=swapouts() - swaps)
                    atomic_json(root / 'smoke.json', smoke)
                    status('smoke_complete', epoch=epoch)
                    return
                val_start = time.monotonic()
                status('validation', epoch=epoch)
                val = validate(model, cache, records['validation'], batch_size, args.chunk_size, probability,
                               args.loader_workers, guard, partial(progress, 'validation', val_start))
                dest = root / f'epoch-{epoch:03d}.pt'
                if dest.exists():
                    raise ValueError('Preserve existing epoch checkpoint')
                tmp = dest.with_suffix('.tmp')
                torch.save(checkpoint(model, optimizer, identity, epoch, elapsed()), tmp)
                receipt = dict(base, epoch=epoch, batch_size=batch_size, metrics=dict(train=train, validation=val),
                               checkpoint_sha256=digest(tmp), cumulative_wall_seconds=elapsed(),
                               host_new_swapouts=swapouts() - swaps, nas_verified=nas is not None)
                atomic_json(dest.with_suffix('.pending.json'), receipt)
                tmp.replace(dest)
                latest = finalize(dest, receipt)
                print(json.dumps(receipt, allow_nan=False), flush=True)
                evaluate_latest(latest)
            complete = 'weights_complete' if args.async_evaluations else 'complete'
            status(complete if epoch_done == args.total_epochs else 'stage_complete')
        except BaseException as error:
            status('stopped', reason=f'{type(error).__name__}: {error}')
            raise


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('data', 'catalog', 'output', 'parent', 'bridge', 'vocabulary'):
        p.add_argument(f'--{name}', type=Path, required=True)
    for name in ('nas', 'resume', 'jitter-manifest', 'recovery-manifest', 'dense-maps', 'publication-baseline'):
        p.add_argument(f'--{name}', type=Path)
    p.add_argument('--async-evaluations', action='store_true',
                   help='Publish immutable Full60 and training-start jobs every five epochs for an independent worker')
    p.add_argument('--restart-before-first-epoch', action='store_true')
    p.add_argument('--cap-correction-replay', action='store_true',
                   help='Use each expert correction at most once per epoch and transfer spare slots to original routes')
    p.add_argument('--goal-history', action='store_true', help='Append four causal five-control GPS differences')
    p.add_argument('--goal-velocity', action='store_true', help='Append signed closing and lateral velocity to the GPS observation')
    p.add_argument('--gps-dataset', type=Path)
    p.add_argument('--parent-sha256', required=True)
    p.add_argument('--arm', choices=ARM_SOURCES, required=True)
    p.add_argument('--dataset-contract', choices=(DATA_CONTRACT, GOALHOLD_DATA_CONTRACT, simulator_gps.DATA_CONTRACT), default=GOALHOLD_DATA_CONTRACT)
    p.add_argument('--map-size', type=int, choices=tuple(MODEL_CONTRACTS), default=96)
    p.add_argument('--epochs', type=int, choices=range(1, 151), default=50)
    p.add_argument('--total-epochs', type=int, choices=(50, 150), default=50,
                   help='Full learning-rate horizon, including when stopping at an earlier --epochs stage')
    p.add_argument('--seed', type=int, default=20261123)
    p.add_argument('--batch-size', type=int, default=2)
    p.add_argument('--chunk-size', type=int, default=32)
    p.add_argument('--initial-batch-epochs', type=int, default=0)
    p.add_argument('--loader-workers', type=int, choices=range(9), default=0)
    p.add_argument('--episode-cache-gib', type=float, default=0.)
    p.add_argument('--smoke-steps', type=int)
    p.add_argument('--smoke-barrier-dir', type=Path)
    p.add_argument('--wall-seconds', type=float)
    p.add_argument('--fresh-map-encoder', action='store_true')
    p.add_argument('--improved-corrections', type=Path)
    p.add_argument('--improved-corrections-sha256')
    args = p.parse_args(argv)
    if args.publication_baseline and (args.arm != 'combined' or args.total_epochs != 150
                                      or not args.async_evaluations or not args.fresh_map_encoder):
        p.error('Physical selection requires the combined 150-epoch asynchronous fresh-map arm')
    if args.fresh_map_encoder and not (args.dense_maps and args.goal_history):
        p.error('Fresh map initialization requires dense simulator GPS history')
    if bool(args.improved_corrections) != bool(args.improved_corrections_sha256):
        p.error('Supply the training correction directory and pinned manifest SHA-256 together')
    if args.improved_corrections and not (args.fresh_map_encoder and args.arm == 'combined' and args.cap_correction_replay):
        p.error('New on-policy corrections require the capped combined fresh-map run')
    if args.dense_maps and (not args.goal_velocity or args.map_size != 96):
        p.error('Dense maps require --goal-velocity and --map-size 96')
    if args.cap_correction_replay and (not ARM_SOURCES[args.arm] or args.dataset_contract != simulator_gps.DATA_CONTRACT):
        p.error('Capped correction replay requires a simulator GPS run with correction data')
    if args.goal_history and not args.goal_velocity:
        p.error('--goal-history requires --goal-velocity')
    if args.goal_velocity and args.dataset_contract != simulator_gps.DATA_CONTRACT:
        p.error('Signed goal velocity requires the simulator GPS archive')
    if (args.gps_dataset is not None) != (args.dataset_contract == simulator_gps.DATA_CONTRACT):
        p.error('Supply --gps-dataset with the simulator GPS contract')
    if (args.epochs > args.total_epochs or min(args.batch_size, args.chunk_size) <= 0 or not 0 <= args.initial_batch_epochs <= args.epochs
            or not math.isfinite(args.episode_cache_gib) or args.episode_cache_gib < 0
            or (args.smoke_barrier_dir is not None and args.smoke_steps is None)
            or (args.smoke_steps is not None and (args.smoke_steps < 1 or args.resume))
            or (args.wall_seconds is not None and (not math.isfinite(args.wall_seconds) or args.wall_seconds < 1))):
        p.error('Invalid campaign budget, batch size, or smoke/resume combination')
    for kind in ('jitter', 'recovery'):
        if (getattr(args, f'{kind}_manifest') is not None) != (kind in ARM_SOURCES[args.arm]):
            p.error(f'--{kind}-manifest presence must match the selected arm')
    run(args)


if __name__ == '__main__':
    main()
