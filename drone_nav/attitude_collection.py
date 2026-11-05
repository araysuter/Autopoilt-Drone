"""Bounded, source-bound fresh episodic expert data for the 20 Hz contract."""
from __future__ import annotations
import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import time
import numpy as np
from .attitude_contract import CONTRACT, DATASET_CONTRACT, physical_action
from .scene_suite import DIVERSE_FAMILIES

SOURCE_FILES = ('attitude_contract.py', 'attitude_sim.py', 'attitude_collection.py',
    'planner_sim.py', 'sim.py', 'outdoor_env.py', 'scene_suite.py', 'scenes.py', 'recovery_teacher.py')
TRAIN_SEEDS = tuple(range(1100000, 1100120))
VALIDATION_SEEDS = tuple(range(1200000, 1200030))
# All old namespaces are excluded, even where old evaluation reservations were
# not published. Additional audited live/checkpoint reservations are mandatory.
PROTECTED = frozenset(range(1000000))


def file_hash(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024*1024), b''):
            h.update(chunk)
    return h.hexdigest()


def atomic_json(path, value):
    path = Path(path)
    temp = path.with_name(path.name+'.tmp')
    temp.write_text(json.dumps(value, indent=2, sort_keys=True)+'\n')
    os.replace(temp, path)


def source_identity():
    return {name: file_hash(Path(__file__).parent/name) for name in SOURCE_FILES}


def checked_reservations(values):
    if not isinstance(values, list) or any(type(v) is not int or v < 0 for v in values):
        raise ValueError('Reservations must be an explicit JSON list of nonnegative scene seeds')
    return sorted(set(values))


def flight_plan(split, reservations):
    if split not in ('train', 'validation'):
        raise ValueError('Use train or validation')
    reservations = checked_reservations(reservations)
    seeds = TRAIN_SEEDS if split == 'train' else VALIDATION_SEEDS
    if set(seeds) & (set(reservations) | PROTECTED):
        raise ValueError('New split overlaps reserved/evaluated scene seeds')
    return [{'episode_id': f'{split}-{i:03d}', 'seed': seed,
             'family': DIVERSE_FAMILIES[i % len(DIVERSE_FAMILIES)]} for i, seed in enumerate(seeds)]


def _episode_arrays(env):
    from .attitude_sim import AttitudeExpert
    expert = AttitudeExpert(env)
    columns = {key: [] for key in ('frames', 'state', 'previous_actions', 'actions',
        'physical_actions', 'timestamps', 'next_timestamps', 'frame_timestamps', 'terminal', 'physics_ticks',
        'motor_rpm', 'motor_saturated')}
    obs, info = env._observation(), {}
    for _ in range(env.max_steps):
        action, status = expert.action()
        following, _, terminated, truncated, info = env.step(action)
        rpm = np.zeros((12, 4), dtype=np.float32)
        rpm[:info['physics_ticks']] = info['motor_rpm']
        values = {'frames': obs['frame'], 'state': obs['state'],
            'previous_actions': obs['previous_action'], 'actions': info['applied_action'],
            'physical_actions': info['physical_action'], 'timestamps': obs['timestamp'],
            'next_timestamps': following['timestamp'], 'frame_timestamps': obs['frame_timestamp'], 'terminal': terminated or truncated,
            'physics_ticks': info['physics_ticks'], 'motor_rpm': rpm,
            'motor_saturated': info['motor_saturated']}
        for key, value in values.items():
            columns[key].append(value)
        obs = following
        if terminated or truncated:
            break
    dtypes = {'frames': np.uint8, 'timestamps': np.float64, 'next_timestamps': np.float64, 'frame_timestamps': np.float64,
              'terminal': np.bool_, 'physics_ticks': np.int16, 'motor_saturated': np.bool_}
    arrays = {key: np.asarray(value, dtype=dtypes.get(key, np.float32)) for key, value in columns.items()}
    # Full physical outcome and RPM trace are separate provenance. Teacher route
    # costs/geometry do not enter any of these observation/action tensors.
    return arrays, {key: value for key, value in info.items() if key not in ('motor_rpm', 'applied_action', 'physical_action')}


def inspect_completed_dataset(path, *, require_complete=True):
    path = Path(path)
    path = path/'manifest.json' if path.is_dir() else path
    value = json.loads(path.read_text())
    if value.get('contract') != CONTRACT or value.get('dataset_contract') != DATASET_CONTRACT:
        raise ValueError('Incompatible dataset contract')
    if require_complete and value['status'] != 'complete':
        raise ValueError('Dataset collection is incomplete')
    config = value['collection']
    if config['flight_plan'] != flight_plan(value['split'], config['reserved_scene_seeds']):
        raise ValueError('Flight plan differs from reserved fresh episodic split')
    for name, sha in value['source_hashes'].items():
        if file_hash(path.parent/'source-snapshot'/name) != sha:
            raise ValueError('Source snapshot hash differs')
    seen = set()
    for record in value['episodes']:
        directory = record['directory']
        if directory in seen or directory not in {v['episode_id'] for v in config['flight_plan']}:
            raise ValueError('Duplicate or unknown episode')
        seen.add(directory)
        expected = next(v for v in config['flight_plan'] if v['episode_id'] == directory)
        if any(record[key] != expected[key] for key in ('seed', 'family')):
            raise ValueError('Episode scene identity differs')
        for name, spec in record['files'].items():
            if name != 'arrays.npz' or file_hash(path.parent/directory/name) != spec['sha256']:
                raise ValueError('Episode file hash differs')
        if json.loads((path.parent/directory/'episode.json').read_text()) != record:
            raise ValueError('Manifest/episode metadata differs')
        with np.load(path.parent/directory/'arrays.npz', allow_pickle=False) as archive:
            arrays = {key: archive[key] for key in archive.files}
        shapes = {'frames': (224,224,3), 'state': (13,), 'previous_actions': (4,), 'actions': (4,),
                  'physical_actions': (4,), 'timestamps': (), 'next_timestamps': (), 'terminal': (),
                  'frame_timestamps': (), 'physics_ticks': (), 'motor_rpm': (12,4), 'motor_saturated': ()}
        if set(arrays) != set(shapes):
            raise ValueError('Array names differ')
        n = record['n']
        if type(n) is not int or not 1 <= n <= 1200:
            raise ValueError('Invalid episode length')
        for key, tail in shapes.items():
            array = arrays[key]
            if array.shape != (n,*tail) or list(array.shape) != record['arrays'][key]['shape'] or str(array.dtype) != record['arrays'][key]['dtype']:
                raise ValueError(f'Array shape/dtype differs: {key}')
            dtype = {'frames': 'uint8', 'timestamps': 'float64', 'next_timestamps': 'float64',
                     'frame_timestamps': 'float64', 'terminal': 'bool', 'physics_ticks': 'int16',
                     'motor_saturated': 'bool'}.get(key, 'float32')
            if str(array.dtype) != dtype:
                raise ValueError('Contract array dtype differs')
            if not np.isfinite(array).all():
                raise ValueError('Nonfinite data')
        for key in ('actions', 'previous_actions'):
            if np.abs(arrays[key]).max() > 1.000001:
                raise ValueError('Normalized action out of range')
        expected_physical = np.stack([physical_action(a) for a in arrays['actions']])
        if not np.allclose(expected_physical, arrays['physical_actions'], atol=1e-7):
            raise ValueError('Applied normalized/physical actions disagree')
        if not np.array_equal(arrays['previous_actions'][1:], arrays['actions'][:-1]):
            raise ValueError('Previous action causality differs')
        from .attitude_contract import normalized_action
        if not np.allclose(arrays['previous_actions'][0], normalized_action([0,0,0,value['environment']['hover_fraction']]), atol=1e-7):
            raise ValueError('Initial previous action must be explicit hover')
        ticks = arrays['physics_ticks']
        if not np.all((ticks >= 1) & (ticks <= 12)) or np.any(ticks[:-1] != 12):
            raise ValueError('Control/physics cadence differs')
        if arrays['timestamps'][0] != 0 or not np.allclose(arrays['next_timestamps']-arrays['timestamps'], ticks/240, atol=1e-10):
            raise ValueError('Transition timestamps differ')
        if not np.array_equal(arrays['frame_timestamps'], arrays['timestamps']):
            raise ValueError('Camera/telemetry alignment differs')
        if not np.array_equal(arrays['timestamps'][1:], arrays['next_timestamps'][:-1]):
            raise ValueError('Episode timing continuity differs')
        if np.any(arrays['terminal'][:-1]) or not arrays['terminal'][-1]:
            raise ValueError('Episode termination differs')
    if require_complete and len(seen) != len(config['flight_plan']):
        raise ValueError('Missing episodes')
    if value['n'] != sum(e['n'] for e in value['episodes']):
        raise ValueError('Total rows differ')
    return value


def collect(output, *, split, reservations, max_new_episodes=1, max_wall_seconds=900., resume=False,
            max_total_bytes=20*1024**3):
    from .attitude_sim import AttitudeEnv
    import shutil
    import fcntl
    if type(max_new_episodes) is not int or max_new_episodes < 1 or not 0 < max_wall_seconds <= 900:
        raise ValueError('Require positive episode count and wall budget <=900seconds')
    output = Path(output).resolve()
    if output.is_relative_to(Path('/Volumes')):
        from .training import mounted_nas
        ancestor = output
        while not ancestor.exists():
            ancestor = ancestor.parent
        mounted_nas(ancestor)
    if output.exists() != resume:
        raise ValueError('Choose a fresh directory or explicitly resume an existing collection')
    plan = flight_plan(split, reservations)
    source = source_identity()
    config = {'flight_plan': plan, 'reserved_scene_seeds': checked_reservations(reservations),
              'max_steps': 1200, 'max_total_bytes': max_total_bytes}
    output.mkdir(parents=True, exist_ok=True)
    with (output/'.collection.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX|fcntl.LOCK_NB)
        with AttitudeEnv(max_steps=1200) as env:
            if resume:
                value = inspect_completed_dataset(output, require_complete=False)
                if value['collection'] != config or value['source_hashes'] != source or value['environment'] != env.settings():
                    raise ValueError('Resume configuration/source/environment differs')
            else:
                (output/'source-snapshot').mkdir()
                for name in source:
                    shutil.copyfile(Path(__file__).parent/name, output/'source-snapshot'/name)
                value = {'contract': CONTRACT, 'dataset_contract': DATASET_CONTRACT, 'split': split,
                         'status': 'collecting', 'collection': config, 'source_hashes': source,
                         'environment': env.settings(), 'episodes': [], 'n': 0,
                         'created_at_utc': datetime.now(timezone.utc).isoformat()}
            # Recover a fully committed episode after a crash between directory
            # rename and manifest replacement. Validate before adopting evidence.
            for item in plan:
                directory = output/item['episode_id']
                if directory.is_dir() and not any(r['directory'] == item['episode_id'] for r in value['episodes']):
                    record = json.loads((directory/'episode.json').read_text())
                    candidate = {**value, 'episodes': [*value['episodes'], record],
                                 'n': value['n']+record['n']}
                    checkpath = output/'.resume-candidate.json'
                    atomic_json(checkpath, candidate)
                    try:
                        inspect_completed_dataset(checkpath, require_complete=False)
                    finally:
                        checkpath.unlink(missing_ok=True)
                    value = candidate
            def publish():
                value['n'] = sum(v['n'] for v in value['episodes'])
                value['status'] = 'complete' if len(value['episodes']) == len(plan) else 'collecting'
                atomic_json(output/'manifest.json', value)
            publish()
            started, committed = time.monotonic(), 0
            for item in plan:
                if any(row['directory'] == item['episode_id'] for row in value['episodes']):
                    continue
                if committed >= max_new_episodes or time.monotonic()-started >= max_wall_seconds:
                    break
                used = sum(p.stat().st_size for p in output.rglob('*') if p.is_file())
                # Reserve worst-case uncompressed next episode so compression
                # ratio assumptions can never cause a disk-budget overrun.
                if used+1200*224*224*3+16*1024**2 > max_total_bytes or shutil.disk_usage(output).free < 2*1024**3:
                    raise ValueError('Collection disk budget/free-space guard reached')
                if source_identity() != source:
                    raise ValueError('Source changed during collection')
                env.reset(seed=item['seed'], family=item['family'])
                arrays, outcome = _episode_arrays(env)
                directory = output/item['episode_id']
                if directory.exists():
                    raise ValueError('Uncommitted episode directory exists; inspect it before removal')
                pending = output/(item['episode_id']+'.pending')
                if pending.exists():
                    shutil.rmtree(pending)
                pending.mkdir()
                np.savez_compressed(pending/'arrays.npz', **arrays)
                record = {**item, 'directory': item['episode_id'], 'split': split, 'n': len(arrays['state']),
                    'outcome': outcome, 'eligible_for_training': bool(outcome['success']),
                    'sequence_duration_seconds': outcome['simulation_time'],
                    'long_context_episode': bool(outcome['simulation_time'] >= 20.),
                    'files': {'arrays.npz': {'sha256': file_hash(pending/'arrays.npz'), 'bytes': (pending/'arrays.npz').stat().st_size}},
                    'arrays': {key: {'shape': list(a.shape), 'dtype': str(a.dtype)} for key,a in arrays.items()}}
                atomic_json(pending/'episode.json', record)
                os.replace(pending, directory)
                value['episodes'].append(record)
                committed += 1
                publish()
                print(json.dumps({'episode': item['episode_id'], 'n': record['n'], 'outcome': outcome}), flush=True)
    inspect_completed_dataset(output, require_complete=False)
    return output/'manifest.json'


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command', required=True)
    run = sub.add_parser('collect')
    run.add_argument('--output', type=Path, required=True)
    run.add_argument('--split', choices=('train','validation'), required=True)
    run.add_argument('--reservations', type=Path, required=True)
    run.add_argument('--max-new-episodes', type=int, default=1)
    run.add_argument('--max-wall-seconds', type=float, default=900.)
    run.add_argument('--max-total-gib', type=float, default=20.)
    run.add_argument('--resume', action='store_true')
    check = sub.add_parser('validate')
    check.add_argument('manifest', type=Path)
    args = parser.parse_args(argv)
    if args.command == 'validate':
        value = inspect_completed_dataset(args.manifest)
        print(json.dumps({'episodes': len(value['episodes']), 'n': value['n']}))
    else:
        collect(args.output, split=args.split, reservations=json.loads(args.reservations.read_text()),
            max_new_episodes=args.max_new_episodes, max_wall_seconds=args.max_wall_seconds,
            max_total_bytes=int(args.max_total_gib*1024**3), resume=args.resume)

if __name__ == '__main__':
    main()
