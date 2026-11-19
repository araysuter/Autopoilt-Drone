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

from .levit_training import atomic_json, digest, swapouts
from .real_slam_data import load_episode, manifest_records, verify_replay_qa
from .real_slam_model import MAP_PREPROCESSING, MODEL_CONTRACTS, PARENT_SHA256, RealSlamPolicy, load_warmstart
from .slam96_training import (checkpoint, critical_mask, optimizer_for, restore_checkpoint,
                              resume_preflight, set_epoch_lr, summarize, train_batch)
from .velocity_training import mirror_file, strict_mps, verified_nas_path

TRAINER_CONTRACT = 'catalog-stella-recovery96-weight-fork-tbptt-warmcos50-v1'
SOURCE_FILES = (
    'real_slam_training.py', 'real_slam_data.py', 'real_slam_model.py', 'real_slam_evaluation.py',
    'catalog_collection.py', 'catalog_replay.py', 'visual_slam.py', 'slam96_training.py', 'slam_training.py',
    'recovery96_model.py', 'recovery96_evaluation.py', 'recovery96_env.py', 'recovery96_collection.py',
    'slam96_model.py', 'slam_model.py', 'velocity_model.py', 'velocity_training.py',
    'velocity_control.py', 'planner_sim.py', 'attitude_sim.py', 'scene_suite.py',
    'scenes.py', 'sim.py', 'levit_training.py', 'attitude_collection.py',
)



def prepare(args, routes, catalog_sha, stella, camera, mapper_config, guard):
    records, manifests, coverage = {}, {}, {}
    critical = total = 0
    for split in ('train', 'validation', 'development'):
        manifest = args.data / split / 'manifest.json'
        manifests[split] = digest(manifest)
        split_records, measured = manifest_records(manifest, split, routes, catalog_sha, stella,
                                                    camera, mapper_config, guard)
        if split != 'development':
            records[split] = split_records
        lineage_changes = nonzero_maps = 0
        for record in split_records:
            guard()
            episode = load_episode(record)
            lineage_changes += verify_replay_qa(record)
            nonzero_maps += int(episode['maps'].flatten(1).any(dim=1).sum())
            if split == 'train':
                labels = critical_mask(episode['actions'], record['scenario'] != 'baseline')
                critical += int(labels.sum())
                total += len(labels)
        coverage[split] = dict(by_scenario=measured, lineage_changes=lineage_changes,
                               nonzero_map_controls=nonzero_maps,
                               blank_map_controls=measured['all']['controls'] - nonzero_maps)
        if digest(manifest) != manifests[split]:
            raise ValueError(f'{split} manifest changed during preparation')
    probability = critical / total
    if not 0 < probability < 1:
        raise ValueError('Need both ordinary and critical training targets')
    return records, manifests, probability, coverage


def episode_batch(records, *, map_size=224):
    episodes = []
    for record in records:
        episode = load_episode(record, map_size=map_size)
        episode['critical'] = critical_mask(episode['actions'], record['scenario'] != 'baseline')
        episodes.append(episode)
    return episodes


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

    model_contract = MODEL_CONTRACTS[args.map_size]
    map_preprocessing = MAP_PREPROCESSING[args.map_size]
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
        atomic_json(args.output / 'status.json', dict(stage=stage, trainer_contract=TRAINER_CONTRACT,
                    model_contract=model_contract, map_size=args.map_size, run_id=args.output.name, device='mps', simulator_only=True,
                    last_complete_epoch=epoch_done, epochs=args.epochs, cumulative_wall_seconds=elapsed(),
                    host_new_swapouts=swapouts() - before_swap,
                    updated=time.time(), **fields))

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
        attempt = 0
        while artifact.exists():
            previous = json.loads(artifact.read_text() or '{}')
            if (previous.get('complete') is True and previous.get('checkpoint_sha256') == sha
                    and previous.get('model_contract') == model_contract
                    and previous.get('map_size', 224) == args.map_size):
                result = previous
                mirror(artifact)
                break
            attempt += 1
            artifact = args.output / f'{stem}-retry-{attempt:03d}.json'
        if result is None:
            factory = partial(make_replay_slam, bridge=args.bridge, vocabulary=args.vocabulary,
                              mapper_config=mapper_config)
            try:
                result = evaluate(model, routes, artifact, sha, epoch, slam_factory=factory,
                                  slam_size=slam_size, mapper_config=mapper_config, guard=guard)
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
        module_dir = Path(__file__).resolve().parent
        identity = dict(trainer_contract=TRAINER_CONTRACT, model_contract=model_contract, map_size=args.map_size,
                        map_preprocessing=map_preprocessing,
                        source_sha256={name: digest(module_dir / name) for name in SOURCE_FILES},
                        manifests=manifests, catalog_sha256=catalog_sha, parent_sha256=PARENT_SHA256,
                        parent_weight_transfer='all learned tensors; updated IMU scale buffer; fresh AdamW and seeded RNG',
                        stella=stella, camera=camera, mapper_config=mapper_config, dataset_coverage=coverage,
                        seed=args.seed, batch_size=args.batch_size, chunk_size=args.chunk_size,
                        critical_probability=probability, total_epochs=50, evaluation_every=5,
                        nas_mirror_requested=args.nas is not None)
        model = RealSlamPolicy(map_size=args.map_size)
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
            restore_checkpoint(saved, model, optimizer, identity)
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
            preflight = resume_preflight(model, optimizer, episode_batch(records['train'][:args.batch_size], map_size=args.map_size),
                                         args.output / 'resume-preflight.pt', identity, critical_probability=probability,
                                         chunk_size=args.chunk_size, map_dtype=torch.uint8, guard=guard)
            atomic_json(args.output / 'preflight.json', preflight)
            mirror(args.output / 'preflight.json')

        for epoch in range(epoch_done + 1, args.epochs + 1):
            guard()
            set_epoch_lr(optimizer, epoch)
            metrics = {}
            for split, split_records in records.items():
                training = split == 'train'
                model.train(training)
                order = batches(split_records, args.batch_size, seed=args.seed + epoch if training else None)
                totals = dict(squared=np.zeros(3), critical_squared=np.zeros(3), frames=0,
                              critical_frames=0, weighted_sum=0., updates=0)
                split_start = time.monotonic()
                flights_done = 0
                for batch in order:
                    guard()
                    episodes = episode_batch(batch, map_size=args.map_size)
                    value = train_batch(model, optimizer, episodes, chunk_size=args.chunk_size,
                                        critical_probability=probability, training=training,
                                        map_dtype=torch.uint8, guard=guard)
                    for key in totals:
                        totals[key] += value[key]
                    flights_done += len(batch)
                    status(split, epoch=epoch, flights_done=flights_done,
                           flights_total=len(split_records), frames=totals['frames'],
                           samples_per_second=totals['frames'] / (time.monotonic() - split_start))
                metrics[split] = summarize(totals)
            guard()
            destination = args.output / f'epoch-{epoch:03d}.pt'
            if destination.exists():
                raise ValueError('Epoch checkpoint already exists')
            temp = destination.with_suffix('.tmp')
            torch.save(checkpoint(model, optimizer, identity, epoch, elapsed()), temp)
            receipt = dict(epoch=epoch, metrics=metrics, checkpoint_sha256=digest(temp),
                           model_contract=model_contract, map_size=args.map_size,
                           cumulative_wall_seconds=elapsed(), nas_verified=args.nas is not None,
                           host_new_swapouts=swapouts() - before_swap)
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
    parser.add_argument('--map-size', type=int, choices=tuple(MODEL_CONTRACTS), default=224)
    parser.add_argument('--epochs', type=int, default=50)
    parser.add_argument('--seed', type=int, default=20261119)
    parser.add_argument('--batch-size', type=int, default=2)
    parser.add_argument('--chunk-size', type=int, default=32)
    parser.add_argument('--wall-seconds', type=float)
    args = parser.parse_args(argv)
    if (not 1 <= args.epochs <= 50 or not 1 <= args.batch_size or not 1 <= args.chunk_size
            or (args.wall_seconds is not None and
                (not math.isfinite(args.wall_seconds) or args.wall_seconds < 1))):
        parser.error('Require positive batch and chunk sizes, up to 50 epochs and a positive wall-clock limit when supplied')
    run(args)


if __name__ == '__main__':
    main()
