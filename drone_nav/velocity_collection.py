"""Source-bound CPU simulator teacher curriculum, with controlled disturbances.

This is expert demonstration collection, not DAgger: no learned policy drives
these episodes. Failed flights remain in the artifact and fail eligibility.
"""
from __future__ import annotations
import argparse
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import shutil
import time
import numpy as np
from .attitude_collection import atomic_json, file_hash
from .scene_suite import DIVERSE_FAMILIES

CONTRACT = 'velocity224-gru512-state13-bodyxyyaw20hz-altitudehold-v1'
SCHEMA = 'velocity-recovery-curriculum-v1'
TRAIN_SEEDS = tuple(range(1700000, 1700008))
VALIDATION_SEEDS = tuple(range(1710000, 1710008))
DEVELOPMENT_SEEDS = tuple(range(1720000, 1720008))
FINAL_RESERVED_NAMESPACE = [1730000, 1740000]
DISTURBANCES = ('baseline', 'altitude', 'drift', 'heading')
SOURCE_FILES = ('velocity_collection.py', 'velocity_control.py', 'planner_sim.py',
                'outdoor_env.py', 'scene_suite.py', 'scenes.py', 'sim.py', 'recovery_teacher.py',
                'attitude_sim.py', 'attitude_contract.py')
SHAPES = {'frames': (224,224,3), 'state': (13,), 'actions': (3,),
          'applied_actions': (3,), 'actual_applied_actions': (3,), 'behavior_actor': (), 'timestamps': (), 'next_timestamps': (),
          'terminal': (), 'eligible_for_training': (), 'disturbance_applied': ()}


def flight_plan(split):
    if split not in ('train', 'validation'):
        raise ValueError('Collection permits only train and validation splits')
    seeds = TRAIN_SEEDS if split == 'train' else VALIDATION_SEEDS
    return [{'episode_id': f'{split}-{i:02d}-{kind}', 'seed': seed,
             'family': DIVERSE_FAMILIES[i], 'disturbance': kind,
             'disturbance_time_seconds': None if kind == 'baseline' else 2.}
            for i, seed in enumerate(seeds) for kind in DISTURBANCES]


def _json_value(value):
    if isinstance(value, np.ndarray): return value.tolist()
    if isinstance(value, np.generic): return value.item()
    if isinstance(value, dict): return {key: _json_value(child) for key, child in value.items()}
    if isinstance(value, (list, tuple)): return [_json_value(child) for child in value]
    return value


def _episode(env, expert, *, disturbance, deadline, max_steps=1200, clock=time.monotonic):
    columns = {key: [] for key in SHAPES}
    labels, events = [], []
    obs = env._observation()
    applied = disturbance == 'baseline'
    # Legacy 'recovered' records altitude/vz settling only. Safe goal completion
    # after the scheduled disturbance is the episode qualification criterion.
    recovered = disturbance == 'baseline'
    info, error = {}, None
    terminated = truncated = wall_reached = False
    for index in range(max_steps):
        if clock() >= deadline:
            wall_reached = True
            break
        if not applied and float(obs['timestamp']) >= 2.-1e-8:
            try:
                if hasattr(env, 'apply_disturbance'):
                    env.apply_disturbance(disturbance)
                    obs = env._observation()
                else:
                    from .velocity_control import perturb_velocity_env
                    obs = perturb_velocity_env(env, {'altitude': 'low-altitude',
                        'drift': 'lateral-velocity', 'heading': 'heading-overshoot'}[disturbance])
                events.append({'step': index, 'timestamp': float(obs['timestamp']),
                               'kind': disturbance, 'applied': True})
                applied = True
            except ValueError as failure:
                error = f'unsafe_disturbance_origin: {failure}'
                events.append({'step': index, 'timestamp': float(obs['timestamp']),
                               'kind': disturbance, 'applied': False, 'error': str(failure)})
                break
        try:
            target, status = expert.action()
            target = np.asarray(target, dtype=np.float32)
            valid = (status.get('valid') is True and target.shape == (3,)
                     and np.isfinite(target).all() and np.all(np.abs(target) <= 1.000001))
        except ValueError as failure:
            target, valid = np.zeros(3, np.float32), False
            status = {'valid': False, 'reason': str(failure)}
        if not valid:
            # Preserve the unsafe origin and its raw expert result, without
            # inventing an apparently safe corrective command or executing it.
            error = 'invalid_expert_origin'
            labels.append({'step': index, 'timestamp': float(obs['timestamp']),
                           'valid': False, 'status': _json_value(status),
                           'raw_action': _json_value(target), 'transition_executed': False,
                           'origin_state': _json_value(obs['state'])})
            break
        following, _, terminated, truncated, info = env.step(target)
        actual = np.asarray(info['applied_action'], dtype=np.float32)
        if actual.shape != (3,) or not np.isfinite(actual).all():
            raise ValueError('Simulator applied action violates velocity contract')
        values = {'frames': obs['frame'], 'state': obs['state'], 'actions': target,
                  'applied_actions': actual, 'actual_applied_actions': actual, 'behavior_actor': False, 'timestamps': obs['timestamp'],
                  'next_timestamps': following['timestamp'], 'terminal': terminated or truncated,
                  'eligible_for_training': True, 'disturbance_applied': applied}
        for key in columns: columns[key].append(values[key])
        labels.append({'step': index, 'timestamp': float(obs['timestamp']), 'valid': True,
                       'status': _json_value(status), 'transition_executed': True,
                       'behavior_policy': 'velocity_geometry_expert',
                       'label_policy': 'velocity_geometry_expert'})
        if applied and disturbance != 'baseline':
            # State13 ends in measured altitude; [3:6] is measured velocity.
            state = np.asarray(following['state'])
            if abs(float(state[12])-1.) < .1 and abs(float(state[5])) < .15:
                recovered = True
        obs = following
        if terminated or truncated: break
    dtypes = {'frames': np.uint8, 'timestamps': np.float64, 'next_timestamps': np.float64,
              **{key: np.bool_ for key in ('terminal','eligible_for_training','disturbance_applied','behavior_actor')}}
    arrays = {key: np.asarray(values, dtype=dtypes.get(key, np.float32)).reshape((-1, *SHAPES[key]))
              for key, values in columns.items()}
    outcome = {key: _json_value(value) for key,value in info.items()
               if key not in ('motor_rpm', 'applied_action', 'physical_action')}
    outcome.update(terminated=bool(terminated), truncated=bool(truncated), error=error,
                   wall_budget_reached=wall_reached, disturbance_applied=applied,
                   recovered=bool(recovered), max_steps_reached=len(arrays['state']) == max_steps)
    eligible = bool(len(arrays['state']) and info.get('success') and not info.get('collision')
                    and not info.get('out_of_bounds') and applied and recovered and error is None
                    and not wall_reached and terminated and not truncated)
    outcome['eligible_for_training'] = eligible
    # An entire failed trajectory is explicitly excluded, including valid prefixes.
    if not eligible: arrays['eligible_for_training'][:] = False
    return arrays, labels, events, outcome


def source_identity():
    return {name: file_hash(Path(__file__).parent/name) for name in SOURCE_FILES}


def validate_manifest(path, *, require_complete=True, expected_source_hashes=None):
    path = Path(path)
    if path.is_dir(): path /= 'manifest.json'
    value = json.loads(path.read_text())
    return validate_registered_manifest(path, plan=flight_plan(value['split']),
        schema=SCHEMA, source_files=SOURCE_FILES, require_complete=require_complete,
        expected_source_hashes=expected_source_hashes)


def validate_registered_manifest(path, *, plan, schema, source_files,
                                 require_complete=True, expected_source_hashes=None):
    """Shared causal checks; callers supply their independently frozen registry."""
    path = Path(path)
    if path.is_dir(): path /= 'manifest.json'
    value = json.loads(path.read_text())
    if value.get('schema') != schema or value.get('contract') != CONTRACT:
        raise ValueError('Velocity dataset contract differs')
    if value['collection']['flight_plan'] != plan:
        raise ValueError('Velocity split plan differs')
    if require_complete and (value.get('status') != 'complete' or value.get('eligible_for_training') is not True
                             or len(value['episodes']) != len(plan)):
        raise ValueError('Velocity dataset is incomplete or failed')
    if set(value['source_hashes']) != set(source_files):
        raise ValueError('Source identity file set differs')
    if expected_source_hashes is not None and value['source_hashes'] != expected_source_hashes:
        raise ValueError('Dataset source identity differs from pinned current source')
    for name, sha in value['source_hashes'].items():
        if Path(name).name != name or file_hash(path.parent/'source-snapshot'/name) != sha:
            raise ValueError('Source identity differs')
    for index, record in enumerate(value['episodes']):
        if index >= len(plan) or any(record[key] != item for key,item in plan[index].items()):
            raise ValueError('Episode identity/order differs')
        directory = path.parent/record['episode_id']
        for name in ('arrays.npz', 'labels.json', 'disturbances.json'):
            if file_hash(directory/name) != record['files'][name]['sha256']:
                raise ValueError('Episode file hash differs')
        with np.load(directory/'arrays.npz', allow_pickle=False) as archive:
            if set(archive.files) != set(SHAPES): raise ValueError('Array keys differ')
            n = record['n']
            for key, shape in SHAPES.items():
                array = archive[key]
                if array.shape != (n,*shape) or not np.isfinite(array).all():
                    raise ValueError(f'Invalid velocity array {key}')
            if archive['frames'].dtype != np.uint8: raise ValueError('Frames must be uint8')
            for key in ('terminal', 'eligible_for_training', 'disturbance_applied', 'behavior_actor'):
                if archive[key].dtype != np.bool_:
                    raise ValueError('Episode masks must be boolean')
            if archive['behavior_actor'].any() or not np.array_equal(archive['applied_actions'], archive['actual_applied_actions']):
                raise ValueError('Expert behavior provenance differs')
            if n > 1 and not np.allclose(archive['next_timestamps'][:-1], archive['timestamps'][1:], rtol=0, atol=1e-8):
                raise ValueError('Episode transitions are not contiguous')
            if n and (np.any(archive['terminal'][:-1]) or not np.all(np.diff(archive['timestamps']) > 0)
                      or not np.all(archive['next_timestamps'] > archive['timestamps'])
                      or np.max(np.abs(archive['actions'])) > 1.000001):
                raise ValueError('Episode action/time/terminal contract differs')
            labels = json.loads((directory/'labels.json').read_text())
            if sum(row['transition_executed'] for row in labels) != n:
                raise ValueError('Causal label count differs')
            if require_complete and (not n or not record['eligible_for_training']
                                     or not archive['eligible_for_training'].all()):
                raise ValueError('Episode is ineligible')
            if require_complete:
                outcome = record['outcome']
                if (outcome.get('success') is not True or outcome.get('terminated') is not True
                        or outcome.get('eligible_for_training') is not True
                        or any(outcome.get(key) for key in ('collision', 'out_of_bounds', 'altitude_violation',
                            'truncated', 'error', 'wall_budget_reached'))
                        or outcome.get('disturbance_applied') is not True or outcome.get('recovered') is not True
                        or not archive['terminal'][-1]):
                    raise ValueError('Episode successful terminal outcome differs')
                if len(labels) != n or any(row.get('valid') is not True
                        or row.get('status', {}).get('valid') is not True
                        or row.get('transition_executed') is not True or row.get('step') != i
                        or abs(float(row['timestamp'])-float(archive['timestamps'][i])) > 1e-8
                        or row.get('behavior_policy') != 'velocity_geometry_expert'
                        or row.get('label_policy') != 'velocity_geometry_expert'
                        for i, row in enumerate(labels)):
                    raise ValueError('Causal expert label provenance differs')
                events = json.loads((directory/'disturbances.json').read_text())
                expected_mask = np.ones(n, dtype=np.bool_) if record['disturbance'] == 'baseline' else archive['timestamps'] >= 2.-1e-8
                if not np.array_equal(archive['disturbance_applied'], expected_mask):
                    raise ValueError('Disturbance application mask differs')
                if record['disturbance'] == 'baseline':
                    if events: raise ValueError('Baseline contains a disturbance')
                elif (len(events) != 1 or events[0].get('kind') != record['disturbance']
                        or events[0].get('applied') is not True or events[0].get('step') != 40
                        or abs(float(events[0]['timestamp'])-2.) > 1e-8):
                    raise ValueError('Required two-second disturbance event differs')
    return value


def collect(output, *, split='train', wall_seconds=1800., smoke=False,
            env_factory=None, expert_factory=None):
    if not math.isfinite(wall_seconds) or not 0 < wall_seconds <= 1800:
        raise ValueError('Wall bound must be positive and <=1800 seconds')
    output = Path(output).resolve()
    if output.is_relative_to(Path('/Volumes')):
        raise ValueError('Collect locally; NAS mirroring requires separate mount verification')
    if env_factory is None or expert_factory is None:
        from .velocity_control import VelocityEnv, VelocityExpert
        env_factory = env_factory or VelocityEnv
        expert_factory = expert_factory or VelocityExpert
    plan = flight_plan(split)
    output.mkdir(parents=True, exist_ok=False)
    snapshot = output/'source-snapshot'; snapshot.mkdir()
    sources = {}
    for name in SOURCE_FILES:
        source = Path(__file__).parent/name
        shutil.copyfile(source, snapshot/name)
        sources[name] = file_hash(snapshot/name)
    value = {'schema': SCHEMA, 'contract': CONTRACT, 'split': split,
             'status': 'collecting', 'eligible_for_training': False, 'simulator_only': True,
             'source_hashes': sources, 'created_at_utc': datetime.now(timezone.utc).isoformat(),
             'collection': {'flight_plan': plan, 'device': 'cpu', 'wall_seconds': wall_seconds,
                 'smoke': smoke, 'max_steps': 60 if smoke else 1200,
                 'student_inputs': ['frame', 'state'], 'label_timing': 'preaction_actual_state',
                 'behavior_policy': 'velocity_geometry_expert', 'dagger': False,
                 'development_reserved_seeds': list(DEVELOPMENT_SEEDS),
                 'final_reserved_seed_namespace_half_open': FINAL_RESERVED_NAMESPACE},
             'episodes': []}
    atomic_json(output/'manifest.json', value)
    deadline = time.monotonic()+wall_seconds
    try:
        for item in (plan[:1] if smoke else plan):
            if time.monotonic() >= deadline: break
            env = env_factory(max_steps=60 if smoke else 1200)
            try:
                env.reset(seed=item['seed'], family=item['family'])
                settings = _json_value(env.settings())
                if value.get('environment_metadata', settings) != settings:
                    raise ValueError('Environment settings changed')
                value['environment_metadata'] = settings
                arrays, labels, events, outcome = _episode(env, expert_factory(env),
                    disturbance=item['disturbance'], deadline=deadline,
                    max_steps=60 if smoke else 1200)
            finally:
                env.close()
            directory = output/item['episode_id']; directory.mkdir()
            np.savez_compressed(directory/'arrays.npz', **arrays)
            atomic_json(directory/'labels.json', labels)
            atomic_json(directory/'disturbances.json', events)
            record = {**item, 'directory': item['episode_id'], 'layout_id': f"{item['seed']}:{item['family']}", 'n': len(arrays['state']), 'outcome': outcome,
                      'eligible_for_training': outcome['eligible_for_training'],
                      'files': {name: {'sha256': file_hash(directory/name)}
                                for name in ('arrays.npz','labels.json','disturbances.json')}}
            atomic_json(directory/'episode.json', record)
            value['episodes'].append(record)
            atomic_json(output/'manifest.json', value)
        complete = not smoke and len(value['episodes']) == len(plan)
        eligible = complete and all(row['eligible_for_training'] for row in value['episodes'])
        value.update(status='complete' if eligible else 'failed' if complete else 'incomplete',
                     eligible_for_training=bool(eligible))
    except Exception as failure:
        value.update(status='failed', error=f'{type(failure).__name__}: {failure}')
        atomic_json(output/'manifest.json', value)
        raise
    atomic_json(output/'manifest.json', value)
    validate_manifest(output, require_complete=False)
    return value


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', required=True)
    parser.add_argument('--split', choices=('train','validation'), default='train')
    parser.add_argument('--wall-seconds', type=float, default=1800.)
    parser.add_argument('--smoke', action='store_true')
    args = parser.parse_args()
    value = collect(args.output, split=args.split, wall_seconds=args.wall_seconds, smoke=args.smoke)
    print(json.dumps({'status': value['status'], 'episodes': len(value['episodes']),
                      'eligible_for_training': value['eligible_for_training']}))
    return 0 if value['status'] == 'complete' or args.smoke else 1

if __name__ == '__main__':
    raise SystemExit(main())
