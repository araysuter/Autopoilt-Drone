"""Versioned simulator DAgger observations with causal executed-command history.

A row observes time t, then records up to eight 80 Hz commands AFTER t. Only
row i-1 commands are visible to a policy at row i. Teacher geometry, labels,
status and route costs never enter the student actor. Recovery artifacts replay
an immutable student prefix and then switch once to the teacher.
"""
from __future__ import annotations

from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shutil

import numpy as np

SCHEMA = 'planner-dagger-dataset-v1'
PLAN_SCHEMA = 'planner-dagger-flight-plan-v1'
COMMAND_CONTRACT = 'world-velocity-yaw-80hz-v1'
ENDPOINT_POLICY = 'valid-currentpose-labels-with-failed-recovery-quarantine-v1'
OBSERVATION_CONTRACT = 'mobilenetv3large224-state13-world-waypoints3-v1'
ACTOR_LEGEND = {'0': 'student', '1': 'teacher'}
COMMAND_SEMANTICS = {
    'axes': ['world_vx', 'world_vy', 'world_vz', 'yaw_rate'],
    'units': ['m/s', 'm/s', 'm/s', 'rad/s'], 'hz': 80,
    'tracker_commands': 'scene_blind_tracker_velocity_yaw_setpoints_before_control_noise',
    'executed_commands': 'post_noise_clipped_velocity_yaw_setpoints_passed_to_PlannerEnv.step',
    'physical_meaning': 'requested_setpoints_not_measured_velocity_or_motor_power',
    'measured_velocity': 'states_columns_3_to_5_world_mps',
    'observation_alignment': 'row_i_commands_are_after_observation_i_inputs_use_interval_i_minus_1_only',
    'first_observation_previous_action': 'all_zero_with_availability_false',
}
COMMAND_LOW = np.array([-.65, -.65, -.5, -1.], dtype=np.float32)
COMMAND_HIGH = -COMMAND_LOW
WAYPOINT_LIMITS = np.array([2., 2., .5], dtype=np.float32)
BLOCKED_DIAGNOSTIC_SEEDS = tuple(range(700000, 700120))
ARRAY_SPECS = {
    'frames': (np.uint8, (224, 224, 3)), 'states': (np.float32, (13,)),
    'targets': (np.float32, (3, 3)), 'timestamps': (np.float64, ()),
    'behavior_waypoints': (np.float32, (3, 3)), 'behavior_actor': (np.uint8, ()),
    'expert_valid': (np.bool_, ()), 'expert_status': (np.uint8, ()),
    'endpoint_masks': (np.bool_, ()), 'tracker_commands': (np.float32, (8, 4)),
    'executed_commands': (np.float32, (8, 4)),
    'action_start_timestamps': (np.float64, (8,)),
    'action_end_timestamps': (np.float64, (8,)), 'action_counts': (np.uint8, ()),
    'previous_action_available': (np.bool_, ()),
}


def file_hash(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def canonical_hash(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()).hexdigest()


def atomic_json(path, value):
    temporary = path.with_name(path.name + '.tmp')
    with temporary.open('w') as stream:
        json.dump(value, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write('\n')
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, path)


def safe_path(root, relative):
    if not isinstance(relative, str) or Path(relative).is_absolute() or '..' in Path(relative).parts:
        raise ValueError('dataset file must be a safe relative path')
    candidate = Path(root) / relative
    if any(part.is_symlink() for part in (candidate, *candidate.parents) if part == Path(root) or part.is_relative_to(Path(root))):
        raise ValueError('symlinked dataset files are forbidden')
    result = candidate.resolve()
    if not result.is_relative_to(Path(root).resolve()):
        raise ValueError('dataset file leaves its root')
    return result


def source_identity():
    names = ('dagger_data.py', 'planner_sim.py', 'recovery_teacher.py', 'planner_model.py',
             'temporal_model.py', 'action_temporal_model.py', 'scene_suite.py', 'scenes.py',
             'outdoor_env.py', 'sim.py')
    root = Path(__file__).parent
    return {name: file_hash(root / name) for name in names if (root / name).is_file()}


def previous_interval_action9(executed_commands, action_counts, row):
    """Causal mean4/last4/availability from the previous complete interval only."""
    if not isinstance(row, (int, np.integer)) or row < 0 or row >= len(action_counts):
        raise IndexError('action-history row outside episode')
    result = np.zeros(9, dtype=np.float32)
    if row == 0:
        return result
    count = int(action_counts[row - 1])
    if count != 8:
        raise ValueError('observation after an incomplete 80 Hz action interval')
    commands = np.asarray(executed_commands[row - 1, :count], dtype=np.float32)
    if commands.shape != (8, 4) or not np.isfinite(commands).all() or (commands < COMMAND_LOW - 1e-6).any() or (commands > COMMAND_HIGH + 1e-6).any():
        raise ValueError('invalid previous executed commands')
    result[:4], result[4:8], result[8] = commands.mean(axis=0), commands[-1], 1.
    return result


def normalize_flight_plan(value, split, *, reserved_seeds=()):
    from .scene_suite import DIVERSE_FAMILIES, scene_perturbation_settings
    if isinstance(value, (str, Path)):
        value = json.loads(Path(value).read_text())
    value = json.loads(json.dumps(value, allow_nan=False))
    if split not in ('train', 'validation') or value.get('version') != PLAN_SCHEMA or not value.get('episodes'):
        raise ValueError('invalid DAgger flight plan or split')
    blocked = set(BLOCKED_DIAGNOSTIC_SEEDS) | set(reserved_seeds)
    lower = 800000 if split == 'train' else 900000
    seen, groups = set(), {}
    for item in value['episodes']:
        episode_id = item.get('episode_id')
        if not isinstance(episode_id, str) or not re.fullmatch(r'[a-zA-Z0-9][a-zA-Z0-9_-]{0,100}', episode_id) or episode_id in seen:
            raise ValueError('episode_id must be a distinct safe directory name')
        seen.add(episode_id)
        seed = item.get('seed')
        if type(seed) is not int or seed in blocked or not lower <= seed < lower + 100000:
            raise ValueError('DAgger seed overlaps reserved/diagnostic scenes or split range')
        if item.get('family') not in DIVERSE_FAMILIES or item.get('mode') not in ('student', 'expert', 'expert_recovery'):
            raise ValueError('invalid DAgger family or behavior mode')
        if not isinstance(item.get('reason'), str) or not item['reason'].strip():
            raise ValueError('each flight requires a concrete selection reason')
        perturbation = item.setdefault('scene_perturbation', None)
        scene_perturbation_settings(perturbation)
        group = (item['family'], perturbation)
        if seed in groups and groups[seed] != group:
            raise ValueError('one seed must describe one immutable scene group')
        groups[seed] = group
        if item['mode'] == 'expert_recovery':
            recovery = item.get('recovery_parent', {})
            if split != 'train' or recovery.get('selection_kind') not in ('failure', 'stall'):
                raise ValueError('recovery must originate from a generated training failure/stall')
            if type(recovery.get('teacher_start_row')) is not int or recovery['teacher_start_row'] < 1:
                raise ValueError('recovery takeover must follow a nonempty student prefix')
            for key in ('manifest_sha256', 'episode_json_sha256'):
                if not re.fullmatch(r'[0-9a-f]{64}', recovery.get(key, '')):
                    raise ValueError('recovery requires immutable parent hashes')
            if not Path(recovery.get('manifest_path', '')).is_absolute() or not isinstance(recovery.get('episode_id'), str):
                raise ValueError('recovery requires absolute parent manifest and episode identity')
        elif 'recovery_parent' in item:
            raise ValueError('only expert_recovery flights may declare a recovery parent')
    return value


def _waypoints(value):
    value = np.asarray(value, dtype=np.float32)
    if value.shape != (3, 3) or not np.isfinite(value).all() or (np.abs(value) > WAYPOINT_LIMITS + 1e-6).any():
        raise ValueError('waypoints must be finite bounded FP32[3,3]')
    return value


def _load_actor(checkpoint_path, expected_sha, device):
    if device != 'mps' or os.environ.get('PYTORCH_ENABLE_MPS_FALLBACK') == '1':
        raise ValueError('DAgger actor requires MPS with CPU fallback disabled')
    import torch
    if not torch.backends.mps.is_available():
        raise RuntimeError('Studio MPS unavailable; no fallback')
    if file_hash(checkpoint_path) != expected_sha:
        raise ValueError('student checkpoint SHA256 differs')
    torch.set_num_threads(2)
    torch.manual_seed(0)
    torch.use_deterministic_algorithms(True)
    saved = torch.load(checkpoint_path, map_location='cpu', weights_only=False)
    contract = saved.get('model_contract')
    session = None
    uses_action_history = False
    if contract == OBSERVATION_CONTRACT:
        from .planner_model import MobileNetWaypointPlanner, load_planner_state
        model = MobileNetWaypointPlanner(pretrained=False, fine_tune_blocks=saved.get('config', {}).get('fine_tune_blocks', 3))
        load_planner_state(model, saved)
    elif contract == 'mobilenetv3large224-state13-context16-gru256-waypoints3-v1':
        from .temporal_model import TemporalWaypointPlanner, TemporalPlannerSession, load_temporal_state
        model = TemporalWaypointPlanner()
        load_temporal_state(model, saved)
        session = TemporalPlannerSession(model)
    else:
        from .action_temporal_model import (ActionTemporalWaypointPlanner, ActionTemporalPlannerSession,
            MODEL_CONTRACTS, context_length_from_contract, load_action_temporal_state)
        if contract not in MODEL_CONTRACTS:
            raise ValueError(f'unsupported DAgger student contract: {contract!r}')
        model = ActionTemporalWaypointPlanner(context_length=context_length_from_contract(contract))
        load_action_temporal_state(model, saved)
        session = ActionTemporalPlannerSession(model)
        uses_action_history = True
    model.to(device).eval()
    class Actor:
        def reset(self):
            if session is not None:
                session.reset()
        def predict(self, frame, state, previous_action9):
            with torch.inference_mode():
                image = torch.from_numpy(frame.copy()).to(device)
                telemetry = torch.from_numpy(state.copy()).to(device)
                if uses_action_history:
                    result = session.predict(image, telemetry, torch.from_numpy(previous_action9.copy()).to(device))
                else:
                    result = session.predict(image, telemetry) if session is not None else model(image[None], telemetry[None])[0]
                return _waypoints(result.cpu().numpy())
    return Actor(), {'model_contract': contract, 'device': device, 'torch_version': str(torch.__version__),
                     'torch_intraop_threads': 2, 'torch_seed': 0, 'deterministic_algorithms': True,
                     'mps_fallback': False}, saved


def _checkpoint_reserved_seeds(saved):
    values = set()
    def visit(value):
        if not isinstance(value, dict):
            return
        for key, item in value.items():
            if isinstance(key, str) and 'seed' in key and isinstance(item, (list, tuple)) and all(type(seed) is int for seed in item):
                values.update(item)
            elif isinstance(item, dict):
                visit(item)
    visit(saved)
    return values


def _parent_arrays(item, split, checkpoint_sha):
    spec = item['recovery_parent']
    path = Path(spec['manifest_path'])
    if file_hash(path) != spec['manifest_sha256']:
        raise ValueError('recovery parent manifest SHA256 differs')
    manifest = validate_dagger_manifest(path, check_hashes=False)
    if split != 'train' or manifest['split'] != 'train' or manifest['parent_checkpoint_sha256'] != checkpoint_sha:
        raise ValueError('recovery parent split/checkpoint differs')
    matches = [episode for episode in manifest['episodes'] if episode['episode_id'] == spec['episode_id']]
    if len(matches) != 1:
        raise ValueError('recovery parent episode missing or ambiguous')
    episode = matches[0]
    if episode['mode'] != 'student' or (episode['seed'], episode['family'], episode.get('scene_perturbation')) != (item['seed'], item['family'], item.get('scene_perturbation')):
        raise ValueError('recovery must branch from the exact generated student scene')
    if file_hash(path.parent / episode['episode_id'] / 'episode.json') != spec['episode_json_sha256']:
        raise ValueError('recovery parent episode SHA256 differs')
    row = spec['teacher_start_row']
    if row >= episode['n']:
        raise ValueError('takeover row must be an observed parent row')
    if spec['selection_kind'] == 'failure' and episode['outcome'].get('success', False):
        raise ValueError('recovery failure selection refers to a successful student flight')
    if spec['selection_kind'] == 'stall' and not episode.get('stall_rows'):
        raise ValueError('recovery stall selection lacks a recorded stall onset')
    arrays = _record_arrays_valid(episode, path.parent, check_hashes=True)
    valid = arrays['expert_valid'][:episode['n']]
    invalid_rows = np.flatnonzero(~valid)
    events = [episode['n'] - 1]
    if len(invalid_rows):
        events.append(int(invalid_rows[0]))
    if episode.get('stall_rows'):
        events.append(episode['stall_rows'][0])
    if not valid[row] or row >= min(events):
        raise ValueError('recovery takeover must be teacher-valid before first unsafe/stall onset')
    evidence = spec.get('selection_evidence', {})
    if (evidence.get('selected_takeover_row') != row or evidence.get('selected_teacher_valid') is not True
            or evidence.get('source_expert_valid_sha256') != episode['hashes']['expert_valid']
            or evidence.get('event_row') != min(events)):
        raise ValueError('recovery safe-prefix selection evidence differs')
    return episode, arrays


def _record_arrays_valid(episode, root, *, check_hashes=True):
    n, allocated = episode['n'], episode['allocated_rows']
    if type(n) is not int or type(allocated) is not int or not 1 <= n <= allocated:
        raise ValueError('invalid DAgger observed/allocation row count')
    if episode.get('behavior_actor_legend') != ACTOR_LEGEND:
        raise ValueError('DAgger behavior actor legend differs')
    if set(episode['hashes']) != set(ARRAY_SPECS):
        raise ValueError('missing or unsupported DAgger array hashes')
    arrays = {}
    for key, (dtype, tail) in ARRAY_SPECS.items():
        path = safe_path(root, episode[key])
        if check_hashes and file_hash(path) != episode['hashes'][key]:
            raise ValueError(f'DAgger {key} checksum differs')
        values = np.load(path, mmap_mode='r', allow_pickle=False)
        if values.dtype != dtype or values.shape != (allocated, *tail):
            raise ValueError(f'invalid DAgger {key} array')
        if key != 'frames' and not np.isfinite(values).all():
            raise ValueError(f'nonfinite DAgger {key}')
        if np.any(values[n:] != 0):
            raise ValueError(f'nonzero unused DAgger {key} rows')
        arrays[key] = values
    if not np.allclose(arrays['timestamps'][:n], np.arange(n) / 10., rtol=0, atol=1e-8):
        raise ValueError('DAgger observations must be contiguous at 10 Hz')
    for key in ('targets', 'behavior_waypoints'):
        if (np.abs(arrays[key][:n]) > WAYPOINT_LIMITS + 1e-6).any():
            raise ValueError('DAgger waypoints exceed contract')
    counts = arrays['action_counts'][:n]
    if np.any(counts[:-1] != 8) or not 1 <= counts[-1] <= 8:
        raise ValueError('DAgger interval counts must be eight except terminal suffix')
    np.testing.assert_array_equal(arrays['previous_action_available'][:n], np.arange(n) > 0)
    names, validity = episode['expert_status_legend'], episode['expert_status_validity']
    status = arrays['expert_status'][:n]
    if any(str(int(code)) not in names or type(validity.get(str(int(code)))) is not bool for code in np.unique(status)):
        raise ValueError('invalid DAgger teacher status legend')
    valid = np.array([validity[str(int(code))] for code in status], dtype=np.bool_)
    if not np.array_equal(valid, arrays['expert_valid'][:n]):
        raise ValueError('DAgger teacher validity differs from status')
    expected_mask = valid.copy()
    takeover = episode.get('teacher_start_row')
    actors = np.zeros(n, dtype=np.uint8)
    if episode['mode'] == 'expert':
        actors[:] = 1
    elif episode['mode'] == 'expert_recovery':
        if type(takeover) is not int or not 1 <= takeover < n:
            raise ValueError('invalid recovery teacher start row')
        expected_mask[:takeover] = False
        excluded_failure_rows = int(expected_mask.sum()) if not episode['outcome'].get('success', False) else 0
        if not episode['outcome'].get('success', False):
            expected_mask[:] = False
        if episode.get('excluded_teacher_failure_rows') != excluded_failure_rows:
            raise ValueError('failed teacher recovery exclusion count differs')
        expected_reason = 'failed_expert_recovery_pending_review' if not episode['outcome'].get('success', False) else None
        if episode.get('endpoint_exclusion_reason') != expected_reason:
            raise ValueError('teacher recovery exclusion reason differs')
        actors[takeover:] = 1
        recovery = episode.get('recovery_parent', {})
        metrics = ('max_state_abs_error', 'max_frame_abs_error', 'max_timestamp_abs_error',
                   'max_tracker_command_abs_error', 'max_executed_command_abs_error', 'max_command_timestamp_abs_error')
        if recovery.get('replay_verified') is not True or any(recovery.get(metric) != 0 for metric in metrics):
            raise ValueError('recovery lacks exact verified student prefix replay')
    elif episode['mode'] != 'student' or takeover is not None:
        raise ValueError('invalid DAgger episode behavior')
    if not np.array_equal(expected_mask, arrays['endpoint_masks'][:n]) or not np.array_equal(actors, arrays['behavior_actor'][:n]):
        raise ValueError('DAgger endpoint masks or one-way teacher behavior differs')
    if not np.array_equal(arrays['behavior_waypoints'][:n][actors == 1], arrays['targets'][:n][actors == 1]):
        raise ValueError('teacher behavior differs from teacher labels')
    for row, count in enumerate(counts):
        count = int(count)
        start = arrays['action_start_timestamps'][row, :count]
        end = arrays['action_end_timestamps'][row, :count]
        expected = arrays['timestamps'][row] + np.arange(count) / 80.
        if not np.allclose(start, expected, rtol=0, atol=1e-8) or np.any(end <= start) or np.any(end - start > 1 / 80. + 1e-8):
            raise ValueError('invalid 80 Hz command timestamps')
        if not np.allclose(end[:-1], start[1:], rtol=0, atol=1e-8) or (row < n - 1 and not np.isclose(end[-1], (row + 1) / 10., rtol=0, atol=1e-8)):
            raise ValueError('action interval does not end at the next observation')
        if row == n - 1 and count > 1 and not np.allclose(end[:-1] - start[:-1], 1 / 80., rtol=0, atol=1e-8):
            raise ValueError('nonterminal command step duration differs')
        commands = arrays['executed_commands'][row, :count]
        if (commands < COMMAND_LOW - 1e-6).any() or (commands > COMMAND_HIGH + 1e-6).any():
            raise ValueError('executed commands exceed simulator limits')
        for key in ('tracker_commands', 'executed_commands', 'action_start_timestamps', 'action_end_timestamps'):
            if np.any(arrays[key][row, count:] != 0):
                raise ValueError('unused command slots must be zero')
    if episode.get('included_count') != int(expected_mask.sum()):
        raise ValueError('DAgger endpoint count differs')
    status_counts = dict(Counter(names[str(int(code))] for code in status))
    if status_counts != episode.get('expert_status_counts'):
        raise ValueError('DAgger teacher status counts differ')
    best = np.minimum.accumulate(np.linalg.norm(arrays['states'][:n, :3], axis=1))
    expected_stalls = [i for i in range(20, n) if best[i - 20] - best[i] < .05]
    if episode.get('stall_rows') != expected_stalls:
        raise ValueError('DAgger recorded stall diagnostics differ')
    return arrays


def validate_dagger_manifest(path, *, check_hashes=True, require_complete=True):
    path = Path(path)
    if path.is_dir():
        path = path / 'manifest.json'
    manifest = json.loads(path.read_text())
    if manifest.get('schema_version') != SCHEMA or manifest.get('observation_contract') != OBSERVATION_CONTRACT or manifest.get('command_contract') != COMMAND_CONTRACT:
        raise ValueError('incompatible DAgger dataset contract')
    config = manifest['collection']
    if config.get('endpoint_policy') != ENDPOINT_POLICY or manifest.get('endpoint_policy') != ENDPOINT_POLICY:
        raise ValueError('DAgger teacher endpoint policy differs')
    if config.get('command_semantics') != COMMAND_SEMANTICS or manifest.get('command_semantics') != COMMAND_SEMANTICS:
        raise ValueError('DAgger command setpoint semantics differ')
    if json.loads((path.parent / 'collection.json').read_text()) != config or json.loads((path.parent / 'flight-plan.json').read_text()) != config['flight_plan']:
        raise ValueError('DAgger committed collection/flight-plan metadata differs')
    if canonical_hash({k: v for k, v in config.items() if k != 'config_hash'}) != config.get('config_hash') or config['config_hash'] != manifest.get('collection_config_hash'):
        raise ValueError('DAgger collection provenance hash differs')
    if require_complete and manifest.get('status') != 'complete':
        raise ValueError('DAgger collection is incomplete')
    for key in ('teacher_contract', 'parent_checkpoint_sha256', 'teacher_quality_report_path', 'teacher_quality_report_sha256', 'source_hashes'):
        if manifest.get(key) != config.get(key):
            raise ValueError(f'DAgger manifest {key} differs from collection provenance')
    if not config.get('actor_settings', {}).get('test_only'):
        report = safe_path(path.parent, manifest['teacher_quality_report'])
        validate_teacher_quality_report(report, manifest['teacher_quality_report_sha256'], manifest['teacher_contract'], manifest['source_hashes'], config['teacher_settings'])
    plan = normalize_flight_plan(config['flight_plan'], manifest['split'], reserved_seeds=config['reserved_scene_seeds'])
    planned = {item['episode_id']: item for item in plan['episodes']}
    seen, total, included = set(), 0, 0
    for episode in manifest['episodes']:
        identity = episode['episode_id']
        item = planned.get(identity)
        if (identity in seen or item is None or episode['flight_plan_item'] != item or episode['collection_config_hash'] != config['config_hash']
                or any(episode.get(key) != item.get(key) for key in ('seed', 'family', 'mode', 'scene_perturbation'))):
            raise ValueError('DAgger episode differs from immutable plan')
        seen.add(identity)
        expected_scene = f"{item['family']}:{item['seed']}" + (f":{item['scene_perturbation']}" if item.get('scene_perturbation') else '')
        if episode['scene_id'] != expected_scene or episode['scene_group_id'] != f"{item['family']}:{item['seed']}":
            raise ValueError('DAgger scene identity differs')
        if json.loads((path.parent / identity / 'episode.json').read_text()) != episode:
            raise ValueError('DAgger committed episode metadata differs')
        _record_arrays_valid(episode, path.parent, check_hashes=check_hashes)
        total += episode['n']
        included += episode['included_count']
    if manifest['n'] != total or manifest['included_count'] != included or (require_complete and len(seen) != len(planned)):
        raise ValueError('DAgger manifest totals or completion differ')
    return manifest


def validate_dagger_splits(train_paths, validation_paths, *, check_hashes=True):
    pairs = [[validate_dagger_manifest(path, check_hashes=check_hashes) for path in paths] for paths in (train_paths, validation_paths)]
    for expected, manifests in zip(('train', 'validation'), pairs):
        if not manifests or any(m['split'] != expected for m in manifests):
            raise ValueError('DAgger cache split differs')
    for key in ('seed', 'scene_group_id'):
        groups = [{e[key] for m in manifests for e in m['episodes']} for manifests in pairs]
        if groups[0] & groups[1]:
            raise ValueError('DAgger shared scene group crosses splits')
    for key in ('teacher_contract', 'teacher_quality_report_sha256'):
        if len({m.get(key) for manifests in pairs for m in manifests}) != 1:
            raise ValueError(f'DAgger {key} differs across splits')
    if len({m['source_hashes'].get('recovery_teacher.py') for manifests in pairs for m in manifests}) != 1:
        raise ValueError('DAgger teacher source differs across splits')
    return pairs


def _resume_episode(output, config, item):
    folder = output / item['episode_id']
    if not folder.exists():
        return None
    record = json.loads((folder / 'episode.json').read_text())
    if record.get('flight_plan_item') != item or record.get('collection_config_hash') != config['config_hash']:
        raise ValueError('DAgger resume episode identity differs')
    _record_arrays_valid(record, output, check_hashes=True)
    return record


def _collect_episode(output, config, item, actor, *, env_factory, teacher_factory):
    from .planner_sim import WaypointTracker
    partial, final = output / ('.' + item['episode_id'] + '.partial'), output / item['episode_id']
    import fcntl
    with (output / ('.' + item['episode_id'] + '.lock')).open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        previous = _resume_episode(output, config, item)
        if previous is not None:
            return previous
        if source_identity() != config['source_hashes'] or file_hash(config['parent_checkpoint']) != config['parent_checkpoint_sha256']:
            raise ValueError('DAgger source/checkpoint changed during collection')
        if partial.exists():
            shutil.rmtree(partial)
        partial.mkdir()
        allocated = (config['max_steps'] + 7) // 8
        maps = {key: np.lib.format.open_memmap(partial / (key + '.npy'), mode='w+', dtype=dtype, shape=(allocated, *tail))
                for key, (dtype, tail) in ARRAY_SPECS.items()}
        for values in maps.values():
            values[:] = 0
        parent_episode, parent_arrays = _parent_arrays(item, config['split'], config['parent_checkpoint_sha256']) if item['mode'] == 'expert_recovery' else (None, None)
        takeover = item['recovery_parent']['teacher_start_row'] if parent_arrays is not None else None
        if takeover is not None and takeover >= allocated:
            raise ValueError('recovery limit does not reach teacher takeover')
        actor.reset()
        tracker = WaypointTracker()
        rng = np.random.default_rng(item['seed'] + 73091)
        status_codes, validity, status_counts = {}, {}, Counter()
        replay_errors = {'max_state_abs_error': 0., 'max_frame_abs_error': 0, 'max_timestamp_abs_error': 0.,
                         'max_tracker_command_abs_error': 0., 'max_executed_command_abs_error': 0.,
                         'max_command_timestamp_abs_error': 0.}
        n, row = 0, -1
        env_options = {'family': item['family'], 'suite': config['suite'], 'max_steps': config['max_steps']}
        if item.get('scene_perturbation'):
            env_options['scene_perturbation'] = item['scene_perturbation']
        with env_factory(**env_options) as env:
            obs = env.reset(item['seed'])
            teacher = teacher_factory(env.scene, **config['teacher_settings'])
            while True:
                if obs['planner_due']:
                    row = n
                    if parent_arrays is not None and row <= takeover:
                        for key, current in (('frames', obs['frame']), ('states', obs['state']), ('timestamps', obs['timestamp'])):
                            expected = parent_arrays[key][row]
                            error = float(np.max(np.abs(np.asarray(current, dtype=np.float64) - expected)))
                            metric = {'frames': 'max_frame_abs_error', 'states': 'max_state_abs_error', 'timestamps': 'max_timestamp_abs_error'}[key]
                            replay_errors[metric] = max(replay_errors[metric], error)
                            if not np.array_equal(current, expected):
                                raise ValueError(f'student prefix replay {key} differs before takeover')
                    labels, status = teacher.waypoints(env.raw[:3])
                    labels = _waypoints(labels)
                    if not isinstance(status, dict) or type(status.get('valid')) is not bool or not isinstance(status.get('reason'), str) or not status['reason']:
                        raise ValueError('teacher returned invalid status')
                    reason = status['reason']
                    if reason not in status_codes:
                        if len(status_codes) >= 256:
                            raise ValueError('too many teacher status codes')
                        status_codes[reason] = len(status_codes)
                        validity[str(status_codes[reason])] = status['valid']
                    elif validity[str(status_codes[reason])] != status['valid']:
                        raise ValueError('teacher status reason changed validity')
                    code = status_codes[reason]
                    status_counts[reason] += 1
                    teacher_controls = item['mode'] == 'expert' or (takeover is not None and row >= takeover)
                    if parent_arrays is not None and row < takeover:
                        plan = parent_arrays['behavior_waypoints'][row]
                    elif teacher_controls:
                        plan = labels
                    else:
                        action9 = previous_interval_action9(maps['executed_commands'], maps['action_counts'], row)
                        plan = _waypoints(actor.predict(obs['frame'], obs['state'], action9))
                    maps['frames'][row], maps['states'][row] = obs['frame'], obs['state']
                    maps['targets'][row], maps['timestamps'][row] = labels, obs['timestamp']
                    maps['behavior_waypoints'][row], maps['behavior_actor'][row] = plan, int(teacher_controls)
                    maps['expert_valid'][row], maps['expert_status'][row] = status['valid'], code
                    maps['endpoint_masks'][row] = status['valid'] and (takeover is None or row >= takeover)
                    maps['previous_action_available'][row] = row > 0
                    tracker.set_plan(plan, obs['state'])
                    n += 1
                slot = int(maps['action_counts'][row])
                if slot >= 8:
                    raise ValueError('simulator failed to deliver the next planner observation')
                raw = np.asarray(tracker.action(obs['state']), dtype=np.float32)
                sent = raw.copy()
                if config['control_noise_mps_std']:
                    sent[:3] += rng.normal(0., config['control_noise_mps_std'], 3)
                executed = np.clip(sent, COMMAND_LOW, COMMAND_HIGH).astype(np.float32)
                if parent_arrays is not None and row < takeover:
                    replay_errors['max_tracker_command_abs_error'] = max(replay_errors['max_tracker_command_abs_error'], float(np.max(np.abs(raw - parent_arrays['tracker_commands'][row, slot]))))
                    replay_errors['max_executed_command_abs_error'] = max(replay_errors['max_executed_command_abs_error'], float(np.max(np.abs(executed - parent_arrays['executed_commands'][row, slot]))))
                    if not np.array_equal(raw, parent_arrays['tracker_commands'][row, slot]) or not np.array_equal(executed, parent_arrays['executed_commands'][row, slot]):
                        raise ValueError('student prefix replay tracker/executed commands differ')
                    executed = np.array(parent_arrays['executed_commands'][row, slot], copy=True)
                maps['tracker_commands'][row, slot], maps['executed_commands'][row, slot] = raw, executed
                maps['action_start_timestamps'][row, slot] = obs['timestamp']
                if parent_arrays is not None and row < takeover and obs['timestamp'] != parent_arrays['action_start_timestamps'][row, slot]:
                    raise ValueError('student prefix replay command start timestamp differs')
                obs, _, terminated, truncated, info = env.step(executed)
                maps['action_end_timestamps'][row, slot] = obs['timestamp']
                if parent_arrays is not None and row < takeover:
                    replay_errors['max_command_timestamp_abs_error'] = max(replay_errors['max_command_timestamp_abs_error'], float(abs(obs['timestamp'] - parent_arrays['action_end_timestamps'][row, slot])))
                    if obs['timestamp'] != parent_arrays['action_end_timestamps'][row, slot]:
                        raise ValueError('student prefix replay command end timestamp differs')
                maps['action_counts'][row] += 1
                if terminated or truncated:
                    if takeover is not None and row < takeover:
                        raise ValueError('student prefix terminated before teacher takeover')
                    break
        excluded_teacher_failure_rows = 0
        endpoint_exclusion_reason = None
        if takeover is not None and not info.get('success', False):
            excluded_teacher_failure_rows = int(maps['endpoint_masks'][:n].sum())
            maps['endpoint_masks'][:n] = False
            endpoint_exclusion_reason = 'failed_expert_recovery_pending_review'
        distance = np.linalg.norm(maps['states'][:n, :3], axis=1)
        best = np.minimum.accumulate(distance)
        stalls = [index for index in range(20, n) if best[index - 20] - best[index] < .05]
        episode = {'episode_id': item['episode_id'], 'seed': item['seed'], 'family': item['family'],
                   'scene_perturbation': item.get('scene_perturbation'),
                   'scene_id': f"{item['family']}:{item['seed']}" + (f":{item['scene_perturbation']}" if item.get('scene_perturbation') else ''),
                   'scene_group_id': f"{item['family']}:{item['seed']}", 'mode': item['mode'],
                   'teacher_start_row': takeover, 'n': n, 'allocated_rows': allocated,
                   'included_count': int(maps['endpoint_masks'][:n].sum()),
                   'expert_status_legend': {str(code): reason for reason, code in status_codes.items()},
                   'expert_status_validity': validity, 'expert_status_counts': dict(status_counts),
                   'behavior_actor_legend': ACTOR_LEGEND, 'outcome': info, 'stall_rows': stalls,
                   'excluded_teacher_failure_rows': excluded_teacher_failure_rows,
                   'endpoint_exclusion_reason': endpoint_exclusion_reason,
                   'flight_plan_item': item, 'collection_config_hash': config['config_hash'],
                   **{key: f"{item['episode_id']}/{key}.npy" for key in ARRAY_SPECS}}
        if parent_arrays is not None:
            episode['recovery_parent'] = {**item['recovery_parent'], 'replay_verified': True, **replay_errors}
        for values in maps.values():
            values.flush()
        del values, maps
        for key in ARRAY_SPECS:
            with (partial / (key + '.npy')).open('rb') as stream:
                os.fsync(stream.fileno())
        episode['hashes'] = {key: file_hash(partial / (key + '.npy')) for key in ARRAY_SPECS}
        atomic_json(partial / 'episode.json', episode)
        os.replace(partial, final)
        _record_arrays_valid(episode, output, check_hashes=True)
        return episode


def validate_teacher_quality_report(path, expected_sha256, teacher_contract, source_hashes, teacher_settings=None):
    """Bind collection to a completed accepted teacher gate and exact simulator."""
    path = Path(path)
    if file_hash(path) != expected_sha256:
        raise ValueError('teacher quality report SHA256 differs')
    report = json.loads(path.read_text())
    if ((report.get('schema_version') or report.get('schema')) != 'recovery-teacher-quality-v1'
            or report.get('status') != 'complete' or report.get('gate', {}).get('accepted') is not True):
        raise ValueError('teacher quality report is not a completed accepted gate')
    if report.get('teacher_contract') != teacher_contract or report.get('teacher_source_sha256') != source_hashes.get('recovery_teacher.py'):
        raise ValueError('teacher quality report contract/source differs')
    if report.get('teacher_settings') != (teacher_settings or {'clearance': .35}):
        raise ValueError('teacher quality report teacher settings differ')
    simulator = report.get('simulator_source_hashes', {})
    for name in ('planner_sim.py', 'scenes.py', 'scene_suite.py', 'outdoor_env.py'):
        if simulator.get(name) != source_hashes.get(name):
            raise ValueError('teacher quality report simulator source differs')
    return report


def collect_dagger_dataset(output, flight_plan, parent_checkpoint, *, expected_parent_sha256,
                           split='train', suite='diverse20-v1', teacher_settings=None,
                           device='mps', max_steps=4800, max_seconds=60., control_noise=0.,
                           max_new_episodes=None, resume=False, workers=1, reserved_seeds=(),
                           actor_factory=None, env_factory=None, teacher_factory=None,
                           teacher_quality_report=None, expected_teacher_quality_sha256=None,
                           _test_mode=False):
    """Collect bounded immutable flights on Studio; no remote transfer occurs.

    Worker count is intentionally one: MPS actor state belongs to one episode.
    ``max_new_episodes`` is a coordinator budget, excluded from data identity.
    An interrupted partial flight restarts; committed flight hashes must match.
    """
    if workers != 1 or (device != 'mps' and not _test_mode):
        raise ValueError('DAgger collection requires one Studio MPS actor worker')
    if any(factory is not None for factory in (actor_factory, env_factory, teacher_factory)) and not _test_mode:
        raise ValueError('custom factories are for isolated tests only')
    if type(max_steps) is not int or max_steps < 1 or not math.isfinite(max_seconds) or max_seconds <= 0 or not 0 <= control_noise <= .08:
        raise ValueError('invalid DAgger simulator limits/noise')
    if max_new_episodes is not None and (type(max_new_episodes) is not int or max_new_episodes < 1):
        raise ValueError('max_new_episodes must be positive')
    checkpoint = Path(parent_checkpoint).resolve()
    if file_hash(checkpoint) != expected_parent_sha256:
        raise ValueError('student checkpoint SHA256 differs')
    if actor_factory is None:
        actor, actor_metadata, saved = _load_actor(checkpoint, expected_parent_sha256, device)
    else:
        actor, actor_metadata, saved = actor_factory(), {'device': device, 'test_only': True}, {}
    if env_factory is None:
        from .planner_sim import PlannerEnv
        env_factory = PlannerEnv
    if teacher_factory is None:
        from .recovery_teacher import RecoveryTeacher, TEACHER_CONTRACT
        teacher_factory, teacher_contract = RecoveryTeacher, TEACHER_CONTRACT
    else:
        teacher_contract = 'test-only-teacher-v1'
    from .planner_sim import planner_settings
    if suite != 'diverse20-v1':
        raise ValueError('new DAgger collection requires explicit diverse20-v1 scenes')
    blocked = sorted(set(reserved_seeds) | set(BLOCKED_DIAGNOSTIC_SEEDS) | _checkpoint_reserved_seeds(saved))
    plan = normalize_flight_plan(flight_plan, split, reserved_seeds=blocked)
    sources = source_identity()
    quality_path = Path(teacher_quality_report).resolve() if teacher_quality_report is not None else None
    if not _test_mode or quality_path is not None:
        if quality_path is None or expected_teacher_quality_sha256 is None:
            raise ValueError('production collection requires an approved immutable teacher quality report')
        validate_teacher_quality_report(quality_path, expected_teacher_quality_sha256, teacher_contract, sources, teacher_settings)
    config = {'version': 'planner-dagger-collection-v1', 'flight_plan': plan, 'split': split, 'suite': suite,
              'parent_checkpoint': str(checkpoint), 'parent_checkpoint_sha256': expected_parent_sha256,
              'teacher_contract': teacher_contract, 'teacher_settings': teacher_settings or {'clearance': .35},
              'command_semantics': COMMAND_SEMANTICS, 'endpoint_policy': ENDPOINT_POLICY,
              'actor_settings': actor_metadata, 'max_steps': min(max_steps, max(1, int(max_seconds * 80))),
              'control_noise_mps_std': control_noise, 'source_hashes': sources,
              'teacher_quality_report_path': str(quality_path) if quality_path else None,
              'teacher_quality_report_sha256': expected_teacher_quality_sha256,
              'environment_metadata': planner_settings(suite), 'reserved_scene_seeds': blocked}
    config['config_hash'] = canonical_hash(config)
    output = Path(output).resolve()
    if output.exists() and not resume:
        raise FileExistsError('choose a new DAgger dataset directory or explicit resume')
    if resume and not output.is_dir():
        raise FileNotFoundError('cannot resume a missing DAgger dataset')
    output.mkdir(parents=True, exist_ok=True)
    import fcntl
    with (output / '.collection.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if resume:
            if json.loads((output / 'collection.json').read_text()) != config:
                raise ValueError('DAgger resume configuration/source/checkpoint differs')
        else:
            atomic_json(output / 'collection.json', config)
            atomic_json(output / 'flight-plan.json', plan)
            if quality_path is not None:
                shutil.copyfile(quality_path, output / 'teacher-quality.json')
        if quality_path is not None and file_hash(output / 'teacher-quality.json') != expected_teacher_quality_sha256:
            raise ValueError('committed teacher quality report SHA256 differs')
        completed = {item['episode_id']: record for item in plan['episodes']
                     if (record := _resume_episode(output, config, item)) is not None}
        def publish():
            episodes = [completed[item['episode_id']] for item in plan['episodes'] if item['episode_id'] in completed]
            value = {'schema_version': SCHEMA, 'observation_contract': OBSERVATION_CONTRACT,
                     'command_contract': COMMAND_CONTRACT, 'command_semantics': COMMAND_SEMANTICS,
                     'endpoint_policy': ENDPOINT_POLICY,
                     'suite': suite, 'split': split,
                     'status': 'complete' if len(episodes) == len(plan['episodes']) else 'collecting',
                     'parent_checkpoint_sha256': expected_parent_sha256, 'teacher_contract': teacher_contract,
                     'collection': config, 'collection_config_hash': config['config_hash'],
                     'requested_episodes': len(plan['episodes']), 'episodes': episodes,
                     'n': sum(e['n'] for e in episodes), 'included_count': sum(e['included_count'] for e in episodes),
                     'source_hashes': config['source_hashes'], 'created_at_utc': created,
                     'teacher_quality_report_path': config['teacher_quality_report_path'],
                     'teacher_quality_report_sha256': config['teacher_quality_report_sha256'],
                     'teacher_quality_report': 'teacher-quality.json' if quality_path else None}
            atomic_json(output / 'manifest.json', value)
        created = json.loads((output / 'manifest.json').read_text())['created_at_utc'] if (output / 'manifest.json').exists() else datetime.now(timezone.utc).isoformat()
        publish()
        pending = [item for item in plan['episodes'] if item['episode_id'] not in completed]
        if max_new_episodes is not None:
            pending = pending[:max_new_episodes]
        for item in pending:
            record = _collect_episode(output, config, item, actor, env_factory=env_factory, teacher_factory=teacher_factory)
            completed[item['episode_id']] = record
            publish()
            print(json.dumps({'episode_id': record['episode_id'], 'mode': record['mode'], 'n': record['n'],
                              'included_count': record['included_count'], 'outcome': record['outcome']}), flush=True)
    return output / 'manifest.json'


def select_recovery_plan(student_manifest, *, max_episodes=40, before_failure_rows=20, max_forks_per_episode=1):
    """Choose valid takeover prefixes BEFORE first unsafe/stall onset.

    Stored expert validity is authoritative. Scan backwards from 20/40-row
    pre-onset targets, excluding row zero and every row at/after the first
    invalid teacher label or stall. A source with no safe prefix is recorded
    as rejected; if no source qualifies, fail without inventing a correction.
    Raw student observations are never modified or dropped.
    """
    if (type(max_episodes) is not int or max_episodes < 1 or type(before_failure_rows) is not int or before_failure_rows < 1
            or type(max_forks_per_episode) is not int or not 1 <= max_forks_per_episode <= 2):
        raise ValueError('recovery selection limits must be positive integers')
    path = Path(student_manifest).resolve()
    source = validate_dagger_manifest(path, check_hashes=False)
    if source['split'] != 'train' or any(e['mode'] != 'student' for e in source['episodes']):
        raise ValueError('recovery selection requires pure student generated TRAIN data')
    candidates, rejected = {}, []
    for episode in source['episodes']:
        valid = np.load(safe_path(path.parent, episode['expert_valid']), mmap_mode='r', allow_pickle=False)[:episode['n']]
        invalid_rows = np.flatnonzero(~valid)
        first_invalid = int(invalid_rows[0]) if len(invalid_rows) else None
        first_stall = episode.get('stall_rows', [None])[0] if episode.get('stall_rows') else None
        kind = 'failure' if not episode['outcome'].get('success', False) else 'stall'
        if kind == 'stall' and first_stall is None:
            continue
        events = [(episode['n'] - 1, 'terminal_failure' if kind == 'failure' else 'terminal_observation')]
        if first_invalid is not None:
            events.append((first_invalid, 'first_invalid_teacher'))
        if first_stall is not None:
            events.append((first_stall, 'first_stall'))
        event_row, event_kind = min(events, key=lambda event: (event[0], event[1]))
        chosen = set()
        for fork in range(max_forks_per_episode):
            backoff = before_failure_rows * (fork + 1)
            requested = max(1, event_row - backoff)
            eligible = valid & (np.arange(episode['n']) >= 1) & (np.arange(episode['n']) < event_row)
            rows = np.flatnonzero(eligible & (np.arange(episode['n']) <= requested))
            if not len(rows):
                continue
            row = int(rows[-1])
            if row in chosen:
                continue
            chosen.add(row)
            evidence = {'version': 'earliest-unsafe-or-stall-onset-backscan-v1',
                'event_kind': event_kind, 'event_row': event_row, 'first_invalid_teacher_row': first_invalid,
                'first_stall_row': first_stall, 'requested_backoff_rows': backoff,
                'requested_takeover_row': requested, 'selected_takeover_row': row,
                'scanback_rows': requested - row, 'selected_teacher_valid': True,
                'source_expert_valid_sha256': episode['hashes']['expert_valid'],
                'raw_student_episode_preserved': True}
            candidates.setdefault(episode['family'], []).append((episode, row, kind, evidence))
        if not chosen:
            rejected.append({'episode_id': episode['episode_id'], 'seed': episode['seed'],
                'reason': 'no_safe_nonempty_prefix_before_first_unsafe_or_stall',
                'event_row': event_row, 'event_kind': event_kind,
                'source_expert_valid_sha256': episode['hashes']['expert_valid']})
    selected = []
    manifest_sha = file_hash(path)
    while candidates and len(selected) < max_episodes:
        for family in sorted(list(candidates)):
            episode, row, kind, evidence = candidates[family].pop(0)
            selected.append({'episode_id': f"recovery-{episode['seed']}-{row}-{len(selected):04d}",
                'seed': episode['seed'], 'family': family, 'scene_perturbation': episode.get('scene_perturbation'),
                'mode': 'expert_recovery', 'reason': f'generated_train_student_{kind}',
                'recovery_parent': {'manifest_path': str(path), 'manifest_sha256': manifest_sha,
                    'episode_id': episode['episode_id'],
                    'episode_json_sha256': file_hash(path.parent / episode['episode_id'] / 'episode.json'),
                    'teacher_start_row': row, 'selection_kind': kind, 'selection_evidence': evidence}})
            if not candidates[family]:
                del candidates[family]
            if len(selected) == max_episodes:
                break
    if not selected:
        raise ValueError('no safe generated training failure/stall prefix; no correction plan created')
    return normalize_flight_plan({'version': PLAN_SCHEMA, 'episodes': selected,
        'provenance': {'selection': 'generated-train-safe-pre-onset-prefixes-v2',
                       'student_manifest_sha256': manifest_sha, 'before_failure_rows': before_failure_rows,
                       'max_forks_per_episode': max_forks_per_episode,
                       'rejected_episodes': rejected, 'raw_student_episodes_preserved': True}}, 'train')
