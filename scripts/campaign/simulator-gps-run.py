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


def check(config, paths):
    for flag in ('cap_correction_replay', 'goal_velocity'):
        if type(config.get(flag, False)) is not bool:
            raise ValueError(f'{flag} must be a JSON boolean')
    if config.get('map_size', 96) not in (96, 224):
        raise ValueError('Select a 96 or 224 pixel policy map')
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
        counts[kind] = [len(records), sum(row['n'] for row in records)]
        if kind == 'train':
            for key in ('bridge', 'vocabulary'):
                if digest(paths[key]) != original['stella'][key + '_sha256']:
                    raise ValueError(f'Staged Stella {key} differs')
    if digest(paths['parent']) != config['parent_sha256'] or not os.access(paths['bridge'], os.X_OK):
        raise ValueError('Parent weights or Stella executable differ')
    for package in ('torch', 'numpy', 'timm', 'pybullet', 'gym_pybullet_drones'):
        if importlib.util.find_spec(package) is None:
            raise ValueError(f'Missing runtime dependency {package}')
    print(json.dumps(dict(status='inputs_verified', cap_correction_replay=config.get('cap_correction_replay', False), goal_velocity=config.get('goal_velocity', False), map_size=config.get('map_size', 96), episodes_and_frames=counts, index_sha256=config['index_sha256'])), flush=True)


def commands(config, paths, root):
    common = [arg for key in ('data', 'catalog', 'bridge', 'vocabulary') for arg in ('--' + key, str(paths[key]))]
    run = root / 'runs' / 'combined'
    python = [sys.executable, '-u', '-m']
    train = python + ['drone_nav.real_slam_campaign_training', *common, '--output', str(run),
                      '--arm', 'combined', '--parent-sha256', config['parent_sha256'], '--dataset-contract', DATA_CONTRACT,
                      '--async-evaluations', '--map-size', str(config.get('map_size', 96)), '--epochs', '50', '--batch-size', '2',
                      '--chunk-size', '32', '--loader-workers', '0', '--episode-cache-gib', '0']
    for flag in ('cap_correction_replay', 'goal_velocity'):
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
                        '--through-epoch', '50', '--coordinator-pid', str(os.getpid())]
    return train, flights


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('config', type=Path)
    modes = parser.add_mutually_exclusive_group(required=True)
    modes.add_argument('--check', action='store_true')
    modes.add_argument('--start', action='store_true')
    args = parser.parse_args()
    config = json.loads(args.config.read_bytes())
    paths = {k: Path(v).resolve(strict=True) for k, v in config['inputs'].items()}
    root = args.config.resolve().parent
    check(config, paths)
    if args.check:
        return
    env = dict(os.environ, PYTORCH_ENABLE_MPS_FALLBACK='0', DRONE_FULL60_WORKERS='1',
               OMP_NUM_THREADS='2', OPENBLAS_NUM_THREADS='1')
    with (root / 'campaign.lock').open('a+') as lock, (root / 'training.log').open('a') as tlog, (root / 'flights.log').open('a') as flog:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        train, flights = commands(config, paths, root)
        status_file = root / 'runs' / 'combined' / 'status.json'
        status = json.loads(status_file.read_bytes()) if status_file.exists() else {}
        worker = subprocess.Popen(flights, env=env, stdout=flog, stderr=subprocess.STDOUT)
        try:
            if status.get('stage') != 'weights_complete':
                subprocess.run(train, env=env, stdout=tlog, stderr=subprocess.STDOUT, check=True)
            if worker.wait():
                raise RuntimeError('Flight evaluation failed. See flights.log.')
        finally:
            if worker.poll() is None:
                worker.terminate()
                worker.wait()


if __name__ == '__main__':
    main()
