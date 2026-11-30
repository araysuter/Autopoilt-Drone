"""Check a staged simulator GPS run. Training and its flight worker require --start."""
import argparse
import fcntl
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys

from drone_nav.prepare_gps_dataset import SOURCES, bind_records, digest
from drone_nav.simulator_gps import DATA_CONTRACT, identity


def validate_recipe(config):
    for flag in ('cap_correction_replay', 'goal_velocity', 'goal_history', 'dense_stella', 'fresh_map_encoder'):
        if type(config.get(flag, False)) is not bool:
            raise ValueError(f'{flag} must be a JSON boolean')
    if config.get('map_size', 96) not in (96, 224):
        raise ValueError('Select a 96 or 224 pixel policy map')
    workers = config.get('replay_workers', 1)
    if type(workers) is not int or not 1 <= workers <= 16:
        raise ValueError('Select 1 to 16 independent camera replay workers')
    epochs = config.get('epochs', 50)
    if type(epochs) is not int or epochs not in (50, 150):
        raise ValueError('Select the 50 or 150 epoch schedule')
    target = config.get('stop_after_epoch', epochs)
    if type(target) is not int or not 5 <= target <= epochs:
        raise ValueError('Stop epoch must fall between the first evaluation and the schedule end')
    if config.get('fresh_map_encoder') and not (config.get('dense_stella') and config.get('goal_history')):
        raise ValueError('Fresh map initialization requires a dense history policy')
    if config.get('goal_history') and not config.get('goal_velocity'):
        raise ValueError('Goal history requires live GPS and signed velocity')
    if config.get('dense_stella') and (not config.get('goal_velocity') or config.get('map_size', 96) != 96):
        raise ValueError('Dense Stella replay requires the 96 pixel signed velocity policy')


def check(config, paths):
    validate_recipe(config)
    if ('improved_corrections' in paths) != bool(config.get('improved_corrections_sha256')):
        raise ValueError('Bind the improved correction bank and its manifest digest together')
    if 'improved_corrections' in paths and not (config.get('fresh_map_encoder') and config.get('cap_correction_replay')):
        raise ValueError('New correction data requires the capped fresh-map recipe')
    if 'final_registration' in paths and digest(paths['final_registration']) != config.get('final_registration_sha256'):
        raise ValueError('Reserved final registration commitment differs')
    index_file = paths['gps_dataset'] / 'index.json'
    index = json.loads(index_file.read_bytes())
    if (digest(index_file) != config['index_sha256'] or index['sensor'] != identity()
            or index['contract'] != DATA_CONTRACT or digest(paths['catalog']) != index['catalog_sha256']):
        raise ValueError('Staged GPS index, sensor or route catalog differs')
    counts = {}
    for kind in SOURCES:
        manifest = paths.get(kind + '_manifest', paths['data'] / kind / 'manifest.json')
        original = json.loads(manifest.read_bytes())
        records = original['episodes']
        bind_records(paths['gps_dataset'], index, kind, records, digest(manifest))
        if config.get('goal_velocity', False):
            from drone_nav.simulator_goal_velocity import bind_velocity_records
            for row in records:
                row['qa_path'] = manifest.parent / row['directory'] / 'qa.npz'
            bind_velocity_records(records)
            if config.get('goal_history'):
                from drone_nav.simulator_goal_history import bind_history_records
                bind_history_records(records)
        counts[kind] = [len(records), sum(row['n'] for row in records)]
        if kind == 'train':
            for key in ('bridge', 'vocabulary'):
                if digest(paths[key]) != original['stella'][key + '_sha256']:
                    raise ValueError(f'Staged Stella {key} differs')
    if digest(paths['parent']) != config['parent_sha256'] or not os.access(paths['bridge'], os.X_OK):
        raise ValueError('Parent weights or Stella executable differ')
    if 'improved_corrections' in paths:
        from drone_nav.catalog_collection import load_catalog
        from drone_nav.improved_campaign_recipe import correction_records
        _, routes = load_catalog(paths['catalog'])
        engine = {key + '_sha256': digest(paths[key]) for key in ('bridge', 'vocabulary')}
        rows, checksum = correction_records(paths['improved_corrections'], config['parent_sha256'], engine, routes)
        if checksum != config['improved_corrections_sha256']:
            raise ValueError('Improved training correction manifest differs')
        counts['on_policy_recovery'] = [len(rows), sum(row['n'] - row['takeover_step'] for row in rows)]
    for package in ('torch', 'numpy', 'timm', 'pybullet', 'gym_pybullet_drones'):
        if importlib.util.find_spec(package) is None:
            raise ValueError(f'Missing runtime dependency {package}')
    print(json.dumps(dict(status='inputs_verified', episodes_and_frames=counts, epochs=config.get('epochs', 50),
                          cap_correction_replay=config.get('cap_correction_replay', False),
                          goal_velocity=config.get('goal_velocity', False), goal_history=config.get('goal_history', False),
                          dense_stella=config.get('dense_stella', False), replay_workers=config.get('replay_workers', 1),
                          map_size=config.get('map_size', 96),
                          index_sha256=config['index_sha256'])), flush=True)


def commands(config, paths, root):
    common = [arg for key in ('data', 'catalog', 'bridge', 'vocabulary') for arg in ('--' + key, str(paths[key]))]
    run = root / 'runs' / 'combined'
    python = [sys.executable, '-u', '-m']
    epochs = str(config.get('epochs', 50))
    target = str(config.get('stop_after_epoch', epochs))
    train = python + ['drone_nav.mps_campaign_learner', *common, '--output', str(run),
                      '--arm', 'combined', '--parent-sha256', config['parent_sha256'], '--dataset-contract', DATA_CONTRACT,
                      '--async-evaluations', '--map-size', str(config.get('map_size', 96)), '--epochs', target, '--total-epochs', epochs, '--batch-size', '2',
                      '--chunk-size', '32', '--loader-workers', '0', '--episode-cache-gib', '0']
    for flag in ('cap_correction_replay', 'goal_velocity', 'goal_history', 'fresh_map_encoder'):
        if config.get(flag, False):
            train.append('--' + flag.replace('_', '-'))
    for key in ('parent', 'gps_dataset', 'jitter_manifest', 'recovery_manifest'):
        train.extend(('--' + key.replace('_', '-'), str(paths[key])))
    # The checkpoint is published before latest.json. The trainer verifies
    # the newest checkpoint and can finalize an interrupted pending receipt.
    checkpoints = sorted(run.glob('epoch-*.pt'))
    if checkpoints:
        train.extend(('--resume', str(checkpoints[-1])))
    elif (run / 'status.json').is_file():
        train.append('--restart-before-first-epoch')
    flights = python + ['drone_nav.real_slam_async_flights', *common, '--root', str(root), '--arms', 'combined',
                        '--through-epoch', epochs, '--coordinator-pid', str(os.getpid())]
    if target != epochs:
        flights[flights.index('drone_nav.real_slam_async_flights')] = 'drone_nav.staged_campaign_flights'
        flights.extend(('--stop-after-epoch', target))
    if 'improved_corrections' in paths:
        train.extend(('--improved-corrections', str(paths['improved_corrections']),
                      '--improved-corrections-sha256', config['improved_corrections_sha256']))
    if 'publication_baseline' in paths:
        for cmd in (train, flights):
            cmd.extend(('--publication-baseline', str(paths['publication_baseline'])))
    if config.get('dense_stella'):
        for cmd in (train, flights):
            cmd.extend(('--dense-maps', str(paths.get('dense_maps', root / 'dense-maps'))))
    return train, flights


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('config', type=Path)
    modes = parser.add_mutually_exclusive_group(required=True)
    modes.add_argument('--check', action='store_true')
    modes.add_argument('--start', action='store_true')
    modes.add_argument('--prepare-maps', action='store_true', help='Build the dense map dataset only, then exit')
    modes.add_argument('--prepare-original-maps', action='store_true', help='Build the 363 original-route map recordings only')
    args = parser.parse_args()
    config = json.loads(args.config.read_bytes())
    paths = {k: Path(v).resolve(strict=True) for k, v in config['inputs'].items()}
    root = args.config.resolve().parent
    check(config, paths)
    if (args.prepare_maps or args.prepare_original_maps) and not config.get('dense_stella'):
        parser.error('Map preparation requires a dense Stella run')
    bank = paths.get('dense_maps', root / 'dense-maps')
    if 'dense_maps' in paths and (args.prepare_maps or args.prepare_original_maps):
        parser.error('A referenced completed map bank is read only')
    if config.get('dense_stella'):
        from drone_nav import dense_stella_data
        if args.check:
            dense_stella_data.check_inputs(paths)
            if (bank / 'index.json').exists():
                dense_stella_data.check(paths, bank)
                print('All dense map recordings verified.', flush=True)
            else:
                print('Dense map replay is pending. Start will finish replay before opening the GPU.', flush=True)
    if args.check:
        return
    def prepare():
        with (root / 'map-preparation.lock').open('a+') as map_lock:
            fcntl.flock(map_lock, fcntl.LOCK_EX)
            options = {'workers': config.get('replay_workers', 1)}
            if args.prepare_original_maps:
                options['originals_only'] = True
            print('Preparing dense Stella maps. Progress is saved per recording.', flush=True)
            dense_stella_data.build(paths, bank, **options)
            if not args.prepare_original_maps:
                dense_stella_data.check(paths, bank)
    if args.prepare_maps or args.prepare_original_maps:
        prepare()
        return
    env = dict(os.environ, PYTORCH_ENABLE_MPS_FALLBACK='0', DRONE_FULL60_WORKERS='1',
               OMP_NUM_THREADS='2', OPENBLAS_NUM_THREADS='1')
    with (root / 'campaign.lock').open('a+') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if 'dense_maps' in paths:
            dense_stella_data.check(paths, bank)
        elif config.get('dense_stella'):
            prepare()
        run_training(config, paths, root, env)


def check_completed_run(config, root):
    run = root / 'runs' / 'combined'
    status_path = run / 'status.json'
    if not status_path.exists():
        return
    status = json.loads(status_path.read_bytes())
    if status.get('stage') != 'weights_complete':
        return
    horizon = config.get('epochs', 50)
    terminal = run / f'epoch-{horizon:03d}.pt'
    identity = json.loads((run / 'identity.json').read_bytes())
    if (status.get('last_complete_epoch') != horizon or identity.get('total_epochs') != horizon
            or not terminal.is_file() or not terminal.with_suffix('.json').is_file()):
        raise ValueError('Completed run has a different horizon or missing terminal checkpoint and receipt')


def run_training(config, paths, root, env):
    check_completed_run(config, root)
    train, flights = commands(config, paths, root)
    with (root / 'training.log').open('a') as tlog, (root / 'flights.log').open('a') as flog:
        worker = subprocess.Popen(flights, env=env, stdout=flog, stderr=subprocess.STDOUT)
        learner = None
        try:
            # Resuming even a finished learner verifies its checkpoint and identity
            # and republishes missing jobs without repeating any optimizer updates.
            learner = subprocess.Popen(train, env=env, stdout=tlog, stderr=subprocess.STDOUT)
            while learner.poll() is None:
                if worker.poll() not in (None, 0):
                    raise RuntimeError('Flight evaluation failed. See flights.log.')
                try:
                    learner.wait(timeout=1)
                except subprocess.TimeoutExpired:
                    continue
            if learner.returncode:
                raise subprocess.CalledProcessError(learner.returncode, train)
            if worker.wait():
                raise RuntimeError('Flight evaluation failed. See flights.log.')
        finally:
            for process in (learner, worker):
                if process is not None and process.poll() is None:
                    process.terminate()
                    process.wait()


if __name__ == '__main__':
    main()
