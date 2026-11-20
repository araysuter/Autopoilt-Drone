#!/usr/bin/env python3
"""Durable, locked sequential map-resolution training with independent archive."""
import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

PARENT_SHA256 = 'b4c3840e7500985bb25192a425f9359c1c0d62ed967b674817cb81c15a3ff0ac'
COUNTS = {'train': 203, 'validation': 140, 'development': 20}
HOLD_CONTRACT = 'catalog-stella-goalhold-velocity-v2'


def atomic(path, value):
    tmp = path.with_name(path.name + '.tmp')
    tmp.write_text(json.dumps(value, indent=2) + '\n')
    os.replace(tmp, path)


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def receipt_valid(path):
    result = json.loads(path.read_text())
    return (result['episodes'] == COUNTS and bool(result.get('nas')) and
            result['hf']['status'] == 'complete_restore_verified' and
            result['hf']['repo'] == 'araysuter/Drone-Approved363-VisualSLAM')


def acquire(path):
    handle = path.open('a+')
    fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
    return handle


def mps_oom(text):
    lower = text.lower()
    return ('mps backend out of memory' in lower or 'mps out of memory' in lower
            or 'out of memory on mps' in lower)


def archive_worker(root):
    status, receipt = root / 'publication-status.json', root / 'archive-receipt.json'
    with acquire(root / 'archive-queue.lock'):
        try:
            if receipt.exists():
                if not receipt_valid(receipt):
                    raise ValueError('Existing archive receipt failed verification')
            else:
                partial = root / 'archive-receipt.json.partial'
                source, collection = root / 'replay-source', root / 'collection'
                atomic(status, {'state': 'running', 'pid': os.getpid(), 'updated_unix': time.time()})
                with partial.open('w') as out, (root / 'archive-queue.log').open('a') as log:
                    subprocess.run([sys.executable, str(source / 'scripts/archive-approved-slam.py'),
                        '--catalog', str(root / 'approved-routes.json'), '--train', str(collection / 'train'),
                        '--validation', str(collection / 'validation'), '--development', str(collection / 'development'),
                        '--staging', str(root / 'archive-stage'), '--native-runtime', str(root / 'native-runtime-sha256.json'),
                        '--publish-nas', '--upload'], cwd=source, stdout=out, stderr=log, check=True)
                if not receipt_valid(partial):
                    raise ValueError('Archive receipt failed verification')
                os.replace(partial, receipt)
            atomic(status, {'state': 'complete_restore_verified', 'receipt': str(receipt), 'updated_unix': time.time()})
        except BaseException as exc:
            atomic(status, {'state': 'failed', 'error': f'{type(exc).__name__}: {exc}', 'updated_unix': time.time()})
            raise


def ready(collection, *, goalhold=False):
    for split, count in COUNTS.items():
        try:
            data = json.loads((collection / split / 'manifest.json').read_text())
        except (FileNotFoundError, json.JSONDecodeError):
            return False
        if data.get('status') != 'complete' or data.get('failures') or len(data.get('episodes', [])) != count:
            return False
        if goalhold:
            episodes = data['episodes']
            if (data.get('schema') != HOLD_CONTRACT or data.get('split') != split
                    or data.get('capture_only') is not False or data.get('replay_realtime') is not True
                    or len({row['route_id'] for row in episodes}) != count
                    or not all(row.get('physics_qualified') is True and row.get('goal_hold_steps') == 20
                               and 0 <= row.get('terminal_hold_max_distance_m', 1) < .22
                               and 0 <= row.get('terminal_hold_max_speed_m_s', 1) < .08
                               for row in episodes)):
                raise ValueError(f'Completed {split} manifest does not qualify for goal-hold v2')
    return True


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--parent', type=Path)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument('--archive-worker', action='store_true')
    modes.add_argument('--goalhold', action='store_true', help='Train on the independently archived goal-hold v2 dataset')
    parser.add_argument('--batch-size', type=int, default=2)
    parser.add_argument('--initial-batch-epochs', type=int, default=0)
    parser.add_argument('--loader-workers', type=int, default=0)
    parser.add_argument('--eval-workers', type=int, choices=range(1, 5),
                        help='Independent Full60 flights to evaluate at once')
    parser.add_argument('--cache-gib-96', type=float, default=0)
    parser.add_argument('--cache-gib-224', type=float, default=0)
    args = parser.parse_args()
    root = args.root.resolve()
    if args.archive_worker:
        archive_worker(root)
        return
    if args.parent is None:
        parser.error('--parent is required')
    if (args.batch_size < 1 or not 0 <= args.initial_batch_epochs <= 50 or args.loader_workers < 0
            or min(args.cache_gib_96, args.cache_gib_224) < 0):
        parser.error('Invalid batch, initial epoch, loader or cache setting')
    parent = args.parent.resolve()
    source, collection = root / ('source' if args.goalhold else 'replay-source'), root / 'collection'
    catalog, bridge, vocab = root / 'approved-routes.json', root / 'replay-bin/drone-stella-bridge', root / 'replay-bin/orb_vocab.fbow'
    receipt = root / ('archive-v2-receipt.json' if args.goalhold else 'archive-receipt.json')
    publication = root / ('archive-v2-status.json' if args.goalhold else 'publication-status.json')
    arms = [{'map_size': size, 'directory': str(root / f'train-map{size}-50'), 'state': 'queued'} for size in (96, 224)]
    previous_queue_path = root / 'training-queue.json'
    previous_queue = json.loads(previous_queue_path.read_text()) if previous_queue_path.exists() else {}
    eval_workers = args.eval_workers or int(os.environ.get('DRONE_FULL60_WORKERS', previous_queue.get('eval_workers', 1)))
    if not 1 <= eval_workers <= 4:
        parser.error('Full60 evaluation requires 1 to 4 workers')
    queue = {'schema': 'map-comparison-queue-v1', 'parent': str(parent), 'parent_sha256': PARENT_SHA256,
             'seed': 20261119, 'batch_size': args.batch_size, 'initial_batch_epochs': args.initial_batch_epochs,
             'loader_workers': args.loader_workers, 'eval_workers': eval_workers, 'cache_gib_96': args.cache_gib_96,
             'cache_gib_224': args.cache_gib_224, 'chunk_size': 32, 'epochs': 50,
             'dataset_state': 'waiting', 'publication': {'state': 'waiting', 'receipt': str(receipt)},
             'training_state': 'waiting', 'arms': arms}
    if args.goalhold:
        queue.update(schema='goalhold-map-comparison-queue-v2', dataset_contract=HOLD_CONTRACT)
    if previous_queue and previous_queue.get('schema') != queue['schema']:
        raise ValueError('Queue directory belongs to a different campaign contract')
    if previous_queue.get('oom_recovery'):
        queue['oom_recovery'] = previous_queue['oom_recovery']

    def save():
        if publication.exists():
            queue['publication'] = json.loads(publication.read_text())
        queue['updated_unix'] = time.time()
        atomic(root / 'training-queue.json', queue)

    env = {**os.environ, 'PYTHONUNBUFFERED': '1', 'PYTORCH_ENABLE_MPS_FALLBACK': '0',
           'OMP_NUM_THREADS': '2', 'OPENBLAS_NUM_THREADS': '1',
           'PYTHONPATH': f"{source}:{Path.home() / 'ai/drone-levit-001/.runtime/model-deps'}",
           'HF_XET_CACHE': str(root / 'hf-xet-cache'), 'DRONE_FULL60_WORKERS': str(eval_workers)}
    with acquire(root / 'map-comparison-queue.lock'):
        save()
        try:
            if digest(parent) != PARENT_SHA256:
                raise ValueError('Selected parent checkpoint hash differs')
            while not ready(collection, goalhold=args.goalhold):
                save()
                time.sleep(30)
            queue['dataset_state'] = 'complete'
            subprocess.run(['bash', str(root / 'verify-native-runtime.sh'), '--verify'], check=True, env=env)
            if not args.goalhold:
                try:
                    archive_lock = acquire(root / 'archive-queue.lock')
                except BlockingIOError:
                    archive_lock = None
                if archive_lock is not None:
                    archive_lock.close()
                    subprocess.Popen([sys.executable, str(Path(__file__).resolve()), '--root', str(root), '--archive-worker'],
                                     cwd=source, env=env, start_new_session=True,
                                     stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            queue['training_state'] = 'running'
            save()
            recovered_oom = bool(queue.get('oom_recovery'))
            effective_workers = 0 if recovered_oom else args.loader_workers
            effective_cache = ({96: 0, 224: 0} if recovered_oom else
                               {96: args.cache_gib_96, 224: args.cache_gib_224})
            for arm in arms:
                output = Path(arm['directory'])
                status_path = output / 'status.json'
                previous = json.loads(status_path.read_text()) if status_path.exists() else {}
                if previous.get('stage') == 'complete' and previous.get('last_complete_epoch') == 50:
                    arm['state'] = 'complete'
                    save()
                    continue
                while True:
                    if output.exists():
                        with acquire(output / 'run.lock'):
                            checkpoints = sorted(output.glob('epoch-*.pt'))
                            if not checkpoints and any(p.name != 'run.lock' for p in output.iterdir()):
                                preserved = output.with_name(output.name + f'.interrupted-{time.time_ns()}')
                                output.rename(preserved)
                                arm.setdefault('preserved_interrupted_directories', []).append(str(preserved))
                    else:
                        checkpoints = []
                    cmd = [sys.executable, '-u', '-m', 'drone_nav.real_slam_training', '--data', str(collection),
                       '--catalog', str(catalog), '--parent', str(parent), '--bridge', str(bridge),
                       '--vocabulary', str(vocab), '--output', str(output), '--epochs', '50', '--map-size',
                       str(arm['map_size']), '--seed', '20261119', '--batch-size', str(args.batch_size),
                       '--chunk-size', '32', '--initial-batch-epochs', str(args.initial_batch_epochs),
                       '--loader-workers', str(effective_workers), '--episode-cache-gib',
                       str(effective_cache[arm['map_size']])]
                    if args.goalhold:
                        cmd.extend(['--dataset-contract', HOLD_CONTRACT])
                    if checkpoints:
                        cmd.extend(['--resume', str(checkpoints[-1])])
                    log_path = root / f"train-map{arm['map_size']}-50.log"
                    offset = log_path.stat().st_size if log_path.exists() else 0
                    with log_path.open('a') as log:
                        child = subprocess.Popen(cmd, cwd=source, env=env, stdout=log, stderr=subprocess.STDOUT)
                        arm.update(state='running', pid=child.pid, status_path=str(status_path), command=cmd)
                        save()
                        while child.poll() is None:
                            time.sleep(15)
                            save()
                    if child.returncode:
                        with log_path.open('rb') as log:
                            log.seek(offset)
                            failure_log = log.read().decode('utf-8', errors='replace')
                        if (not recovered_oom and (effective_workers or any(effective_cache.values()))
                                and mps_oom(failure_log)):
                            recovered_oom = True
                            queue['oom_recovery'] = {'arm': arm['map_size'], 'exit_code': child.returncode,
                                'previous_workers': effective_workers, 'previous_cache_gib': effective_cache.copy(),
                                'effective_workers': 0, 'effective_cache_gib': 0,
                                'batch_size_unchanged': args.batch_size, 'retry': 1}
                            effective_workers, effective_cache = 0, {96: 0, 224: 0}
                            arm['state'] = 'retrying_oom'
                            save()
                            continue
                        arm.update(state='failed', exit_code=child.returncode)
                        raise RuntimeError(f"map {arm['map_size']} trainer exited {child.returncode}")
                    final = json.loads(status_path.read_text())
                    if final.get('stage') != 'complete' or final.get('last_complete_epoch') != 50:
                        raise RuntimeError('Trainer exited without 50 completed epochs')
                    arm['state'] = 'complete'
                    save()
                    break
            queue['training_state'] = 'complete'
            save()
            while not args.goalhold and queue['publication']['state'] not in ('complete_restore_verified', 'failed'):
                time.sleep(15)
                save()
        except BaseException as exc:
            queue['training_state'] = 'failed'
            queue['error'] = f'{type(exc).__name__}: {exc}'
            save()
            raise


if __name__ == '__main__':
    main()
