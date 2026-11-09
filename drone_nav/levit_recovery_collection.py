"""Bounded simulator DAgger: frozen epoch76 visits, pre-action expert corrections.

Geometry/status are label provenance only. Student input is RGB/state/actual
previous applied action, with recurrent state reset for every new scene.
"""
from __future__ import annotations
import argparse
from collections import Counter
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import shutil
import time
import numpy as np
from .attitude_collection import atomic_json, file_hash, checked_reservations
from .attitude_contract import CONTRACT
from .scene_suite import DIVERSE_FAMILIES

SCHEMA = 'levit-recovery-dagger-v1'
TRAIN_SEEDS = tuple(range(1500000, 1500040))
SOURCE_FILES = ('levit_recovery_collection.py', 'levit_control_model.py', 'attitude_contract.py',
                'attitude_sim.py', 'attitude_collection.py', 'planner_sim.py', 'outdoor_env.py', 'recovery_teacher.py',
                'scene_suite.py', 'scenes.py', 'sim.py')


def flight_plan(reservations):
    blocked = set(checked_reservations(reservations))
    if blocked & set(TRAIN_SEEDS):
        raise ValueError('Recovery training seeds overlap audited reservations')
    if len(DIVERSE_FAMILIES) != 20:
        raise ValueError('Recovery plan requires the reviewed twenty families')
    return [{'episode_id': f'train-{i:03d}', 'seed': seed,
             'family': DIVERSE_FAMILIES[i % 20]} for i, seed in enumerate(TRAIN_SEEDS)]


def _checkpoint_seeds(value):
    """Conservative recursive exclusion of every explicitly named seed list."""
    found = set()
    if isinstance(value, dict):
        for key, child in value.items():
            if isinstance(key, str) and 'seed' in key.lower() and isinstance(child, (list, tuple, set)) and all(type(v) is int for v in child):
                found.update(child)
            elif isinstance(child, (dict, list, tuple)):
                found.update(_checkpoint_seeds(child))
    elif isinstance(value, (list, tuple)):
        for child in value:
            found.update(_checkpoint_seeds(child))
    return found


def _episode(env, actor, expert, *, deadline, max_steps=1200, clock=time.monotonic):
    keys = ('frames', 'state', 'previous_actions', 'actions', 'learner_actions',
            'applied_actions', 'timestamps', 'eligible_for_training', 'terminal',
            'altitude_issue', 'stalled', 'correction_error')
    columns = {key: [] for key in keys}
    statuses = []
    obs = env._observation()
    actor.reset()
    info, terminated, truncated = {}, False, False
    deadline_reached = False
    for index in range(max_steps):
        if clock() >= deadline:
            deadline_reached = True
            break
        # No terminal observation can reach the expert or actor. Only the source
        # observation of an actual transition is stored, even when it ends a flight.
        try:
            target, status = expert.action()
        except ValueError as error:
            target, status = np.zeros(4), {'valid': False, 'reason': str(error)}
        target = np.asarray(target, dtype=np.float32)
        eligible = bool(status.get('valid') is True and target.shape == (4,)
                        and np.isfinite(target).all() and np.all(np.abs(target) <= 1.000001))
        correction = np.clip(target, -1, 1) if eligible else np.zeros(4, dtype=np.float32)
        action = np.asarray(actor.action(obs), dtype=np.float32)
        if action.shape != (4,) or not np.isfinite(action).all():
            raise ValueError('Learner returned invalid command')
        action = np.clip(action, -1, 1)
        following, _, terminated, truncated, info = env.step(action)
        applied = np.asarray(info['applied_action'], dtype=np.float32)
        values = {'frames': obs['frame'], 'state': obs['state'],
            'previous_actions': obs['previous_action'], 'actions': correction,
            'learner_actions': action, 'applied_actions': applied,
            'timestamps': obs['timestamp'], 'eligible_for_training': eligible,
            'terminal': bool(terminated or truncated),
            'altitude_issue': bool(abs(float(obs['state'][12])-1.) > .25),
            'stalled': bool(index >= 40 and np.linalg.norm(obs['state'][3:6]) < .05),
            'correction_error': float(np.linalg.norm(action-correction)) if eligible else 0.}
        for key in keys:
            columns[key].append(values[key])
        statuses.append({'valid': eligible, 'reason': status.get('reason', 'unspecified')})
        obs = following
        if terminated or truncated:
            break
    dtypes = {'frames': np.uint8, 'timestamps': np.float64,
              **{key: np.bool_ for key in ('eligible_for_training', 'terminal', 'altitude_issue', 'stalled')}}
    arrays = {key: np.asarray(value, dtype=dtypes.get(key, np.float32)) for key, value in columns.items()}
    outcome = {key: value for key, value in info.items()
               if key not in ('motor_rpm', 'applied_action', 'physical_action')}
    outcome.update(terminated=bool(terminated), truncated=bool(truncated),
                   wall_budget_reached=deadline_reached, max_steps_reached=len(statuses) == max_steps)
    return arrays, statuses, outcome


class _MPSActor:
    def __init__(self, saved):
        import torch
        from .levit_control_model import LevitControlPolicy
        if not torch.backends.mps.is_available() or os.environ.get('PYTORCH_ENABLE_MPS_FALLBACK') != '0':
            raise RuntimeError('Strict Studio MPS with fallback disabled is required')
        self.torch = torch
        self.model = LevitControlPolicy(hover_fraction=4/9).to('mps')
        self.model.load_state_dict(saved['model'], strict=True)
        self.model.eval().requires_grad_(False)
        self.reset()

    def reset(self):
        self.hidden = self.model.initial_state(1)

    def action(self, obs):
        t = self.torch
        # The expert object and its status never enter this call.
        with t.inference_mode():
            output, self.hidden = self.model(
                t.from_numpy(obs['frame'].copy()[None]).to('mps'),
                t.from_numpy(obs['state'].copy()[None]).to('mps'),
                t.from_numpy(obs['previous_action'].copy()[None]).to('mps'), self.hidden)
            return output[0].cpu().numpy()


def validate_manifest(path, *, require_complete=True):
    path = Path(path)
    if path.is_dir():
        path /= 'manifest.json'
    value = json.loads(path.read_text())
    if (value.get('schema') != SCHEMA or value.get('contract') != CONTRACT
            or value.get('split') != 'train' or value.get('eligible_for_training') is not True):
        raise ValueError('Recovery training schema/eligibility differs')
    if require_complete and value.get('status') != 'complete':
        raise ValueError('Recovery dataset is incomplete')
    plan = flight_plan(value['collection']['reserved_scene_seeds'])
    if value['collection']['flight_plan'] != plan or value['train_scene_seeds'] != list(TRAIN_SEEDS):
        raise ValueError('Recovery training reservation/flight plan differs')
    if value['checkpoint_epoch'] != 76 or len(value['checkpoint_sha256']) != 64:
        raise ValueError('Recovery behavior must be immutable epoch76')
    if len(value['episodes']) != len(plan) and require_complete:
        raise ValueError('Recovery episode count differs')
    for name, sha in value['source_hashes'].items():
        if file_hash(path.parent/'source-snapshot'/name) != sha:
            raise ValueError('Recovery source snapshot differs')
    for index, record in enumerate(value['episodes']):
        item = plan[index]
        if any(record[key] != item[key] for key in item) or record['directory'] != item['episode_id']:
            raise ValueError('Recovery episode order differs')
        for name in ('arrays.npz', 'labels.json'):
            if file_hash(path.parent/record['directory']/name) != record['files'][name]['sha256']:
                raise ValueError('Recovery episode hash differs')
        labels = json.loads((path.parent/record['directory']/'labels.json').read_text())
        data_path = path.parent/record['directory']/'arrays.npz'
        if file_hash(data_path) != record['files']['arrays.npz']['sha256']:
            raise ValueError('Recovery array hash differs')
        with np.load(data_path, allow_pickle=False) as arrays:
            n = record['n']
            for key, tail in {'frames': (224,224,3), 'state': (13,), 'previous_actions': (4,),
                              'actions': (4,), 'applied_actions': (4,), 'learner_actions': (4,),
                              'timestamps': (), 'eligible_for_training': (), 'terminal': ()}.items():
                if arrays[key].shape != (n, *tail) or not np.isfinite(arrays[key]).all():
                    raise ValueError(f'Invalid recovery array {key}')
            if arrays['frames'].dtype != np.uint8 or len(labels) != n:
                raise ValueError('Recovery frames/labels contract differs')
            if [row['valid'] for row in labels] != arrays['eligible_for_training'].tolist():
                raise ValueError('Recovery label validity provenance differs')
            if record['eligible_for_training'] is not True:
                raise ValueError('Recovery record is not training eligible')
            if n == 0 or np.any(arrays['terminal'][:-1]):
                raise ValueError('Terminal observations or empty recovery episode')
            if arrays['eligible_for_training'].dtype != np.bool_:
                raise ValueError('Recovery validity mask must be boolean')
            if not np.array_equal(arrays['previous_actions'][1:], arrays['applied_actions'][:-1]):
                raise ValueError('Recovery previous action must be actual applied action')
            if not np.all(np.diff(arrays['timestamps']) > 0) or np.max(np.abs(arrays['actions'])) > 1.000001:
                raise ValueError('Recovery labels/time ordering differs')
            if int(arrays['eligible_for_training'].sum()) != record['included_count']:
                raise ValueError('Recovery eligible count differs')
    return value


def collect(output, checkpoint, reservations_path, *, checkpoint_sha256, wall_seconds=900., episode_seconds=20.):
    import torch
    from .attitude_sim import AttitudeEnv, AttitudeExpert
    if not math.isfinite(wall_seconds) or not 1 <= wall_seconds <= 900:
        raise ValueError('Collection wall bound must be <=900 seconds')
    if not math.isfinite(episode_seconds) or not 0 < episode_seconds <= 20:
        raise ValueError('Per-episode bound must be <=20 seconds')
    checkpoint, output = Path(checkpoint).resolve(), Path(output).resolve()
    if output.is_relative_to(Path('/Volumes')):
        raise ValueError('Collect locally; mirror separately after mounted NAS verification')
    if file_hash(checkpoint) != checkpoint_sha256:
        raise ValueError('Behavior checkpoint SHA256 differs')
    saved = torch.load(checkpoint, map_location='cpu', weights_only=False)
    if saved.get('epoch') != 76 or saved.get('metadata', {}).get('model_contract') != CONTRACT:
        raise ValueError('Requires original compatible epoch76 checkpoint')
    reservations = sorted(set(checked_reservations(json.loads(Path(reservations_path).read_text()))) | _checkpoint_seeds(saved))
    plan = flight_plan(reservations)
    actor = _MPSActor(saved)
    output.mkdir(parents=True, exist_ok=False)
    snapshot = output/'source-snapshot'
    snapshot.mkdir()
    sources = {name: file_hash(Path(__file__).parent/name) for name in SOURCE_FILES}
    for name in sources:
        shutil.copyfile(Path(__file__).parent/name, snapshot/name)
    value = {'schema': SCHEMA, 'contract': CONTRACT, 'split': 'train', 'status': 'collecting',
        'eligible_for_training': True, 'simulator_only': True, 'checkpoint_epoch': 76,
        'checkpoint_sha256': checkpoint_sha256, 'train_scene_seeds': list(TRAIN_SEEDS),
        'source_hashes': sources, 'created_at_utc': datetime.now(timezone.utc).isoformat(),
        'collection': {'flight_plan': plan, 'reserved_scene_seeds': reservations,
            'reservations_sha256': file_hash(reservations_path), 'device': 'mps',
            'wall_seconds': wall_seconds, 'episode_seconds': episode_seconds,
            'label_timing': 'expert_before_learner_action_at_nonterminal_source_observation',
            'actions': 'safe_expert_correction_target;invalid_rows_masked_zero',
            'previous_actions': 'actual_previous_applied_learner_command',
            'student_inputs': ['frame', 'state', 'previous_action'],
            'layout_policy': 'new_training_seeds_no_eval_layout_or_geometry_reuse'}, 'episodes': []}
    atomic_json(output/'manifest.json', value)
    started = time.monotonic()
    for item in plan:
        if time.monotonic()-started >= wall_seconds-1:
            break
        env = AttitudeEnv(max_steps=1200)
        try:
            env.reset(seed=item['seed'], family=item['family'])
            settings = env.settings()
            if value.get('environment_metadata', settings) != settings:
                raise ValueError('Environment settings changed')
            value['environment_metadata'] = settings
            arrays, statuses, outcome = _episode(env, actor, AttitudeExpert(env),
                deadline=min(started+wall_seconds-1, time.monotonic()+episode_seconds))
        finally:
            env.close()
        if not len(arrays['frames']):
            break
        directory = output/item['episode_id']
        directory.mkdir()
        np.savez_compressed(directory/'arrays.npz', **arrays)
        atomic_json(directory/'labels.json', statuses)
        record = {**item, 'directory': item['episode_id'], 'n': len(arrays['frames']),
            'included_count': int(arrays['eligible_for_training'].sum()), 'eligible_for_training': True,
            'files': {name: {'sha256': file_hash(directory/name)} for name in ('arrays.npz', 'labels.json')},
            'outcome': outcome}
        value['episodes'].append(record)
        atomic_json(output/'manifest.json', value)
        print(json.dumps(record), flush=True)
    if file_hash(checkpoint) != checkpoint_sha256 or any(file_hash(Path(__file__).parent/name) != sha for name, sha in sources.items()):
        raise ValueError('Behavior checkpoint or collection sources changed')
    value['status'] = 'complete' if len(value['episodes']) == 40 else 'bounded_incomplete'
    value['n'] = sum(record['n'] for record in value['episodes'])
    value['family_counts'] = dict(Counter(record['family'] for record in value['episodes']))
    value['elapsed_seconds'] = time.monotonic()-started
    atomic_json(output/'manifest.json', value)
    validate_manifest(output, require_complete=value['status'] == 'complete')
    return output/'manifest.json'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--checkpoint-sha256', required=True)
    parser.add_argument('--reservations', type=Path, required=True)
    parser.add_argument('--wall-seconds', type=float, default=900.)
    parser.add_argument('--episode-seconds', type=float, default=20.)
    args = parser.parse_args()
    print(collect(args.output, args.checkpoint, args.reservations,
        checkpoint_sha256=args.checkpoint_sha256, wall_seconds=args.wall_seconds,
        episode_seconds=args.episode_seconds))

if __name__ == '__main__':
    main()
