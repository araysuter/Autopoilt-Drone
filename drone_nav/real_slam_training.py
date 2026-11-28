"""Fine-tune the selected 60.25 Recovery96 weights with causal Stella rasters."""
from __future__ import annotations

import argparse
import fcntl
from functools import partial
import json
import math
from pathlib import Path
import random
import time

import numpy as np
import torch

from . import simulator_gps
from .levit_training import atomic_json, digest, swapouts
from .real_slam_cache import EpisodeCache
from .real_slam_data import (DATA_CONTRACT, GOALHOLD_DATA_CONTRACT, GROUND_GOAL_DATA_CONTRACT, LIVE_GOAL_DATA_CONTRACT,
                             load_episode, manifest_records, retain_prepared_ground_goal_state, verify_replay_qa)
from .real_slam_model import (GROUND_MODEL_CONTRACTS, LIVE_GOAL_MODEL_CONTRACTS, MAP_PREPROCESSING, MODEL_CONTRACTS,
                              PARENT_SHA256, RealSlamPolicy, estimator_identity, load_warmstart)
from .slam96_training import (checkpoint, critical_mask, optimizer_for, restore_checkpoint,
                              resume_preflight, set_epoch_lr, summarize, train_batch)
from .velocity_training import mirror_file, strict_mps, verified_nas_path

TRAINER_CONTRACT = 'catalog-stella-recovery96-weight-fork-tbptt-warmcos50-v1'
GOALHOLD_TRAINER_CONTRACT = 'catalog-stella-goalhold-recovery96-weight-fork-tbptt-warmcos50-v2'
LIVE_GOAL_TRAINER_CONTRACT = 'catalog-stella-livegoal-recovery96-weight-fork-tbptt-warmcos50-v3'
GROUND_TRAINER_CONTRACT = 'catalog-stella-groundgoal-recovery96-weight-fork-tbptt-warmcos50-v4'
GOAL_DATA_CONTRACTS = (LIVE_GOAL_DATA_CONTRACT, GROUND_GOAL_DATA_CONTRACT)
SOURCE_FILES = (
    'real_slam_training.py', 'real_slam_cache.py', 'real_slam_data.py', 'real_slam_model.py', 'real_slam_evaluation.py',
    'catalog_collection.py', 'catalog_replay.py', 'visual_slam.py', 'slam96_training.py', 'slam_training.py',
    'recovery96_model.py', 'recovery96_evaluation.py', 'recovery96_env.py', 'recovery96_collection.py',
    'slam96_model.py', 'slam_model.py', 'velocity_model.py', 'velocity_training.py',
    'velocity_control.py', 'planner_sim.py', 'attitude_sim.py', 'scene_suite.py',
    'scenes.py', 'sim.py', 'levit_training.py', 'attitude_collection.py',
)



def prepare(args, routes, catalog_sha, stella, camera, mapper_config, guard):
    records, manifests, coverage = {}, {}, {}
    critical = total = 0
    archive_contract = (GOALHOLD_DATA_CONTRACT if args.dataset_contract == simulator_gps.DATA_CONTRACT
                        else args.dataset_contract)
    for split in ('train', 'validation', 'development'):
        manifest = args.data / split / 'manifest.json'
        manifests[split] = digest(manifest)
        split_records, measured = manifest_records(manifest, split, routes, catalog_sha, stella,
                                                    camera, mapper_config, guard,
                                                    dataset_contract=archive_contract)
        if args.dataset_contract == simulator_gps.DATA_CONTRACT:
            from .prepare_gps_dataset import bind_records
            bind_records(args.gps_dataset, args.gps_index, split, split_records, manifests[split])
            if getattr(args, 'goal_velocity', False):
                from .simulator_goal_velocity import bind_velocity_records
                bind_velocity_records(split_records)
                if getattr(args, 'goal_history', False):
                    from .simulator_goal_history import bind_history_records
                    bind_history_records(split_records)
        dense = getattr(args, 'dense_maps', None) is not None
        if dense:
            from .dense_stella import bind_records as bind_dense
            bind_dense(args.dense_maps, split, split_records, manifests[split])
        if split != 'development':
            records[split] = split_records
        lineage_changes = nonzero_maps = valid_goal_controls = 0
        for record in split_records:
            guard()
            episode = load_episode(record, map_size=96) if dense else load_episode(record)
            lineage_changes += verify_replay_qa(record)
            if split != 'development' and args.dataset_contract == GROUND_GOAL_DATA_CONTRACT:
                retain_prepared_ground_goal_state(record, episode)
            nonzero_maps += int(episode['maps'].flatten(1).any(dim=1).sum())
            if args.dataset_contract in GOAL_DATA_CONTRACTS:
                valid_goal_controls += int(episode['state'][:, 8].count_nonzero())
            if split == 'train':
                labels = episode_critical_mask(episode, record)
                critical += int(labels.sum())
                total += len(labels)
        coverage[split] = dict(by_scenario=measured, lineage_changes=lineage_changes,
                               nonzero_map_controls=nonzero_maps,
                               blank_map_controls=measured['all']['controls'] - nonzero_maps)
        if args.dataset_contract in GOAL_DATA_CONTRACTS:
            coverage[split]['valid_goal_controls'] = valid_goal_controls
        if archive_contract in (GOALHOLD_DATA_CONTRACT, *GOAL_DATA_CONTRACTS):
            coverage[split]['disturbed_launch_flights'] = sum(r['disturbed_launch'] for r in split_records)
            coverage[split]['stationary_nonbaseline_flights'] = sum(
                not r['disturbed_launch'] and r['scenario'] != 'baseline' for r in split_records)
        if digest(manifest) != manifests[split]:
            raise ValueError(f'{split} manifest changed during preparation')
    probability = critical / total
    if not 0 < probability < 1:
        raise ValueError('Need both ordinary and critical training targets')
    return records, manifests, probability, coverage


def episode_critical_mask(episode, record):
    disturbance = record.get('disturbed_launch', record['scenario'] != 'baseline')
    return critical_mask(episode['actions'], disturbance)


def labeled_episodes(episodes, records):
    for episode, record in zip(episodes, records, strict=True):
        episode['critical'] = episode_critical_mask(episode, record)
    return episodes


def episode_batch(records, *, map_size=224):
    return labeled_episodes([load_episode(r, map_size=map_size) for r in records], records)


def checkpoint_identity(saved, current):
    """Allow known scheduler predecessors when every training input still matches."""
    if saved['identity'] == current:
        return current
    if current.get('trainer_contract') in (GOALHOLD_TRAINER_CONTRACT, LIVE_GOAL_TRAINER_CONTRACT, GROUND_TRAINER_CONTRACT):
        raise ValueError('Stopped-goal checkpoint source, data or optimization settings differ')
    sources = dict(current['source_sha256'])
    sources.update({
        'real_slam_training.py': '45640816e185cd750d7aaec45e37ee2831c2c7fba50be9115990f051a9db266f',
    })
    if 'real_slam_data.py' in sources:
        sources['real_slam_data.py'] = '1bbc32448021041fac377a51439cf1241cfd7b629f89a2cd6e6be501df6b7946'
    compatible = dict(current, source_sha256=sources.copy())
    if saved['identity'] == compatible:
        return compatible
    sources.update({
        'real_slam_evaluation.py': '2a72a3798c34a4caea88e658b255aa4660fdfe72f3b7ced0c5b3544fee47dc0c',
        'real_slam_training.py': '2e63e7fef44b2343b896029644a25529fdc85ab7cb1a46fb3052f9a16b27ad4a',
    })
    serial = dict(current, source_sha256=sources)
    if saved['identity'] == serial:
        return serial
    epoch = saved['epoch']
    if type(epoch) is not int or (current['batch_size'] != 2 and epoch > current['initial_batch_epochs']):
        raise ValueError('Batch schedule differs over completed training epochs')
    legacy = dict(current)
    legacy.pop('initial_batch_epochs')
    legacy['batch_size'] = 2
    legacy_sources = sources.copy()
    # SHA of the deployed paired-map trainer before asynchronous CPU loading.
    legacy_sources['real_slam_training.py'] = '617185f7fd873e2b2bfb8962864f577870854dacba2babee8f69bcd89320e8a6'
    legacy_sources.pop('real_slam_cache.py')
    legacy['source_sha256'] = legacy_sources
    if saved['identity'] != legacy:
        raise ValueError('Checkpoint source, data or optimization settings differ')
    return legacy


def batches(records, size, *, seed=None):
    """Group comparable lengths to avoid sending padded tails through LeViT."""
    ordered = sorted(records, key=lambda record: record['n'])
    rng = random.Random(seed)
    result = []
    bucket_size = size * 8
    for offset in range(0, len(ordered), bucket_size):
        bucket = ordered[offset:offset + bucket_size]
        if seed is not None:
            rng.shuffle(bucket)
        result.extend(bucket[i:i + size] for i in range(0, len(bucket), size))
    if seed is not None:
        rng.shuffle(result)
    return result


def run(args):
    from .catalog_collection import camera_metadata, load_catalog
    from .catalog_replay import LOSS_RECOVERY_CONFIG, make_replay_slam
    from .real_slam_evaluation import evaluate

    ground_goal = args.dataset_contract == GROUND_GOAL_DATA_CONTRACT
    live_goal = args.dataset_contract in GOAL_DATA_CONTRACTS
    contracts, trainer_contract = {
        DATA_CONTRACT: (MODEL_CONTRACTS, TRAINER_CONTRACT),
        GOALHOLD_DATA_CONTRACT: (MODEL_CONTRACTS, GOALHOLD_TRAINER_CONTRACT),
        LIVE_GOAL_DATA_CONTRACT: (LIVE_GOAL_MODEL_CONTRACTS, LIVE_GOAL_TRAINER_CONTRACT),
        GROUND_GOAL_DATA_CONTRACT: (GROUND_MODEL_CONTRACTS, GROUND_TRAINER_CONTRACT),
    }[args.dataset_contract]
    model_contract = contracts[args.map_size]
    map_preprocessing = MAP_PREPROCESSING[args.map_size]
    held = args.dataset_contract != DATA_CONTRACT
    dataset_identity = {'dataset_contract': args.dataset_contract} if held else {}
    source_files = SOURCE_FILES
    if held:
        from .real_slam_goalhold_data import HOLD_SOURCE_FILES
        source_files += (*HOLD_SOURCE_FILES, 'real_slam_goalhold_data.py')
    if live_goal:
        source_files += ('goal_estimator.py', 'real_slam_live_goal_data.py')
    if ground_goal:
        source_files += ('ground_odometry.py',)
    strict_mps()
    torch.mps.set_per_process_memory_fraction(.35)
    if args.nas is not None:
        args.nas = verified_nas_path(args.nas)
    if args.output.resolve().is_relative_to(Path('/Volumes')):
        raise ValueError('Active training must be local')
    if digest(args.parent) != PARENT_SHA256:
        raise ValueError('Selected 60.25 parent SHA-256 differs')
    args.output.mkdir(parents=True, exist_ok=True)
    lock_path = args.output / 'run.lock'
    lock = lock_path.open('a+')
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if not args.resume and any(item != lock_path for item in args.output.iterdir()):
            raise ValueError('Fresh run requires empty output')
    except BaseException:
        lock.close()
        raise
    started = time.monotonic()
    cumulative = 0.
    epoch_done = 0
    before_swap = swapouts()
    prior = {}

    def elapsed():
        return cumulative + time.monotonic() - started

    def guard():
        if args.wall_seconds is not None and elapsed() >= args.wall_seconds:
            raise RuntimeError('Cumulative wall-time budget reached')

    def mirror(path):
        return mirror_file(path, args.nas) if args.nas is not None else digest(path)

    def status(stage, **fields):
        atomic_json(args.output / 'status.json', dict(stage=stage, trainer_contract=trainer_contract,
                    model_contract=model_contract, map_size=args.map_size, run_id=args.output.name, device='mps', simulator_only=True,
                    last_complete_epoch=epoch_done, epochs=args.epochs, cumulative_wall_seconds=elapsed(),
                    host_new_swapouts=swapouts() - before_swap,
                    loader_workers=args.loader_workers, episode_cache_gib=args.episode_cache_gib,
                    updated=time.time(), **dataset_identity, **fields))

    def publish_epoch(path, receipt):
        nonlocal epoch_done
        sha = mirror(path)
        if sha != receipt['checkpoint_sha256']:
            raise ValueError('Epoch checkpoint SHA-256 differs')
        receipt_path = path.with_suffix('.json')
        if not receipt_path.exists():
            pending = path.with_suffix('.pending.json')
            pending.replace(receipt_path)
        mirror(receipt_path)
        epoch_done = receipt['epoch']
        latest = dict(epoch=epoch_done, checkpoint_sha256=sha, path=str(path),
                      model_contract=model_contract, map_size=args.map_size)
        atomic_json(args.output / 'latest.json', latest)
        best_validation = args.output / 'best-validation.json'
        mse = receipt['metrics']['validation']['mse']
        if not best_validation.exists() or mse < json.loads(best_validation.read_text())['mse']:
            atomic_json(best_validation, dict(latest, mse=mse))
        return latest

    def evaluate_epoch(model, routes, latest, slam_size):
        epoch, sha = latest['epoch'], latest['checkpoint_sha256']
        status('evaluation', epoch=epoch)
        stem = f'evaluation-{epoch:03d}'
        artifact = args.output / f'{stem}.json'
        result = None
        resume_from = None
        resume_count = 0
        attempt = 0
        while artifact.exists():
            previous = json.loads(artifact.read_text() or '{}')
            matches = (previous.get('epoch') == epoch and previous.get('checkpoint_sha256') == sha
                    and previous.get('model_contract') == model_contract
                    and previous.get('goal_estimator') == dataset_identity.get('goal_estimator')
                    and previous.get('registration') == 'stella-full60-recovery96-task-v1'
                    and previous.get('mapper_config') == mapper_config
                    and previous.get('map_size', 224) == args.map_size)
            if matches and previous.get('complete') is True:
                result = previous
                mirror(artifact)
                break
            rows = previous.get('flights')
            if (matches and previous.get('complete') is False and isinstance(rows, list)
                    and len(rows) > resume_count):
                resume_from = artifact
                resume_count = len(rows)
            del rows, previous
            attempt += 1
            artifact = args.output / f'{stem}-retry-{attempt:03d}.json'
        if result is None:
            factory = partial(make_replay_slam, bridge=args.bridge, vocabulary=args.vocabulary,
                              mapper_config=mapper_config)
            try:
                result = evaluate(model, routes, artifact, sha, epoch, slam_factory=factory,
                                  slam_size=slam_size, mapper_config=mapper_config, guard=guard,
                                  resume_from=resume_from, engine_identity=stella)
            finally:
                if artifact.exists():
                    mirror(artifact)
        best_flight = args.output / 'best-flight.json'
        if result['complete'] and (not best_flight.exists()
                or result['score'] > json.loads(best_flight.read_text())['score']):
            atomic_json(best_flight, dict(latest, score=result['score'], evaluation_path=str(artifact)))

    try:
        runtime_status = args.output / 'status.json'
        if args.resume and runtime_status.exists():
            prior = json.loads(runtime_status.read_text())
        if live_goal:
            dataset_identity['goal_estimator'] = estimator_identity(ground_goal)
        status('preparing')
        torch.manual_seed(args.seed)
        np.random.seed(args.seed)
        random.seed(args.seed)
        torch.set_num_threads(4)
        catalog_sha, routes = load_catalog(args.catalog)
        groups = {split: {r['seed'] for r in routes if r['split'] == split}
                  for split in ('train', 'validation', 'development')}
        expected_counts = dict(train=203, validation=140, development=20)
        if (any(sum(r['split'] == split for r in routes) != count for split, count in expected_counts.items())
                or sum(map(len, groups.values())) != len(set.union(*groups.values()))):
            raise ValueError('Training, validation and development scene seeds must be disjoint and nonempty')
        stella = dict(bridge_sha256=digest(args.bridge), vocabulary_sha256=digest(args.vocabulary))
        train_manifest = json.loads((args.data / 'train' / 'manifest.json').read_text())
        slam_size = train_manifest['camera']['width']
        if type(slam_size) is not int or not 224 <= slam_size <= 640:
            raise ValueError('Invalid Stella camera width')
        camera = camera_metadata(slam_size)
        mapper_config = train_manifest['mapper_config']
        if mapper_config != LOSS_RECOVERY_CONFIG:
            raise ValueError('Training requires the fixed-seed loss-recovery Stella configuration')
        records, manifests, probability, coverage = prepare(
            args, routes, catalog_sha, stella, camera, mapper_config, guard)
        atomic_json(args.output / 'dataset-coverage.json', coverage)
        mirror(args.output / 'dataset-coverage.json')
        cache = EpisodeCache(records['train'] + records['validation'], map_size=args.map_size,
                             budget_bytes=int(args.episode_cache_gib * 1024**3))
        module_dir = Path(__file__).resolve().parent
        identity = dict(trainer_contract=trainer_contract, model_contract=model_contract, map_size=args.map_size,
                        map_preprocessing=map_preprocessing,
                        source_sha256={name: digest(module_dir / name) for name in source_files},
                        manifests=manifests, catalog_sha256=catalog_sha, parent_sha256=PARENT_SHA256,
                        parent_weight_transfer='all learned tensors; updated IMU scale buffer; fresh AdamW and seeded RNG',
                        stella=stella, camera=camera, mapper_config=mapper_config, dataset_coverage=coverage,
                        seed=args.seed, batch_size=args.batch_size, initial_batch_epochs=args.initial_batch_epochs,
                        chunk_size=args.chunk_size,
                        critical_probability=probability, total_epochs=50, evaluation_every=5,
                        nas_mirror_requested=args.nas is not None, **dataset_identity)
        model = RealSlamPolicy(map_size=args.map_size, live_goal=live_goal, ground_goal=ground_goal)
        load_warmstart(model, torch.load(args.parent, map_location='cpu', weights_only=False))
        if not all(parameter.requires_grad for parameter in model.parameters()):
            raise RuntimeError('Every model parameter must be trainable')
        model.to('mps')
        optimizer = optimizer_for(model)
        if args.resume:
            saved_paths = sorted(args.output.glob('epoch-*.pt'))
            if not saved_paths or args.resume.resolve() != saved_paths[-1].resolve():
                raise ValueError('Resume requires the latest local epoch checkpoint')
            receipt_path = args.resume.with_suffix('.json')
            if not receipt_path.exists():
                receipt_path = args.resume.with_suffix('.pending.json')
            receipt = json.loads(receipt_path.read_text())
            if digest(args.resume) != receipt['checkpoint_sha256']:
                raise ValueError('Resume checkpoint SHA-256 differs')
            saved = torch.load(args.resume, map_location='cpu', weights_only=False)
            restore_checkpoint(saved, model, optimizer, checkpoint_identity(saved, identity))
            if saved['epoch'] != receipt['epoch'] or saved['epoch'] > args.epochs:
                raise ValueError('Resume epoch differs from stage request or receipt')
            cumulative = max(saved['cumulative_wall_seconds'], receipt['cumulative_wall_seconds'],
                             prior.get('cumulative_wall_seconds', 0.))
            del saved
            latest = publish_epoch(args.resume, receipt)
            if epoch_done % 5 == 0 or epoch_done == args.epochs:
                evaluate_epoch(model, routes, latest, slam_size)
        atomic_json(args.output / 'identity.json', identity)
        mirror(args.output / 'identity.json')
        if not args.resume:
            start_size = 2 if args.initial_batch_epochs else args.batch_size
            prefix = records['train'][:start_size]
            preflight = resume_preflight(model, optimizer, labeled_episodes([cache.get(r) for r in prefix], prefix),
                                         args.output / 'resume-preflight.pt', identity, critical_probability=probability,
                                         chunk_size=args.chunk_size, map_dtype=torch.uint8, guard=guard)
            atomic_json(args.output / 'preflight.json', preflight)
            mirror(args.output / 'preflight.json')

        for epoch in range(epoch_done + 1, args.epochs + 1):
            guard()
            set_epoch_lr(optimizer, epoch)
            batch_size = 2 if epoch <= args.initial_batch_epochs else args.batch_size
            metrics = {}
            for split, split_records in records.items():
                training = split == 'train'
                model.train(training)
                order = batches(split_records, batch_size, seed=args.seed + epoch if training else None)
                totals = dict(squared=np.zeros(3), critical_squared=np.zeros(3), frames=0,
                              critical_frames=0, weighted_sum=0., updates=0)
                split_start = time.monotonic()
                flights_done = 0
                if args.loader_workers:
                    prepared = cache.iter_batches(order, workers=args.loader_workers, max_pending=args.loader_workers)
                else:
                    prepared = ([cache.get(record) for record in batch] for batch in order)
                for batch, episodes in zip(order, prepared, strict=True):
                    guard()
                    labeled_episodes(episodes, batch)
                    value = train_batch(model, optimizer, episodes, chunk_size=args.chunk_size,
                                        critical_probability=probability, training=training,
                                        map_dtype=torch.uint8, guard=guard)
                    for key in totals:
                        totals[key] += value[key]
                    flights_done += len(batch)
                    status(split, epoch=epoch, batch_size=batch_size, cache_bytes=cache.cached_bytes,
                           flights_done=flights_done,
                           flights_total=len(split_records), frames=totals['frames'],
                           samples_per_second=totals['frames'] / (time.monotonic() - split_start))
                metrics[split] = summarize(totals)
            guard()
            destination = args.output / f'epoch-{epoch:03d}.pt'
            if destination.exists():
                raise ValueError('Epoch checkpoint already exists')
            temp = destination.with_suffix('.tmp')
            torch.save(checkpoint(model, optimizer, identity, epoch, elapsed()), temp)
            receipt = dict(epoch=epoch, batch_size=batch_size, metrics=metrics, checkpoint_sha256=digest(temp),
                           model_contract=model_contract, map_size=args.map_size,
                           cumulative_wall_seconds=elapsed(), nas_verified=args.nas is not None,
                           host_new_swapouts=swapouts() - before_swap, **dataset_identity)
            atomic_json(destination.with_suffix('.pending.json'), receipt)
            temp.replace(destination)
            latest = publish_epoch(destination, receipt)
            print(json.dumps(receipt, allow_nan=False), flush=True)
            if epoch % 5 == 0 or epoch == args.epochs:
                evaluate_epoch(model, routes, latest, slam_size)
        status('complete')
    except BaseException as exc:
        status('stopped', reason=f'{type(exc).__name__}: {exc}')
        raise
    finally:
        lock.close()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('data', 'catalog', 'output', 'parent', 'bridge', 'vocabulary'):
        parser.add_argument(f'--{name}', type=Path, required=True)
    parser.add_argument('--nas', type=Path)
    parser.add_argument('--resume', type=Path)
    parser.add_argument('--dataset-contract', choices=(DATA_CONTRACT, GOALHOLD_DATA_CONTRACT, *GOAL_DATA_CONTRACTS), default=DATA_CONTRACT)
    parser.add_argument('--map-size', type=int, choices=tuple(MODEL_CONTRACTS), default=224)
    parser.add_argument('--epochs', type=int, default=50)
    parser.add_argument('--seed', type=int, default=20261119)
    parser.add_argument('--batch-size', type=int, default=2)
    parser.add_argument('--initial-batch-epochs', type=int, default=0,
                        help='Use batch size two for this many initial epochs in both arms')
    parser.add_argument('--episode-cache-gib', type=float, default=0.)
    parser.add_argument('--loader-workers', type=int, choices=range(0, 9), default=0)
    parser.add_argument('--chunk-size', type=int, default=32)
    parser.add_argument('--wall-seconds', type=float)
    args = parser.parse_args(argv)
    if (not 1 <= args.epochs <= 50 or not 1 <= args.batch_size or not 1 <= args.chunk_size
            or not 0 <= args.initial_batch_epochs <= args.epochs
            or not math.isfinite(args.episode_cache_gib) or args.episode_cache_gib < 0
            or (args.wall_seconds is not None and
                (not math.isfinite(args.wall_seconds) or args.wall_seconds < 1))):
        parser.error('Require positive batch and chunk sizes, up to 50 epochs and a positive wall-clock limit when supplied')
    run(args)


if __name__ == '__main__':
    main()
