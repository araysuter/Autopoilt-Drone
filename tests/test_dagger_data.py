"""Immutable student collection, causal actions, and one-way recovery replay."""
import json
from pathlib import Path

import numpy as np
import pytest

from drone_nav import dagger_data as data


class TinyActor:
    resets = 0
    seen_actions = []
    def reset(self):
        type(self).resets += 1
    def predict(self, frame, state, previous_action9):
        type(self).seen_actions.append(previous_action9.copy())
        return np.tile([.3, .1, 0.], (3, 1)).astype(np.float32)


class TinyTeacher:
    def __init__(self, scene, clearance=.35):
        pass
    def waypoints(self, position):
        return np.tile([-.2, 0., 0.], (3, 1)).astype(np.float32), {'valid': True, 'reason': 'canonical_route'}


class TinyEnv:
    def __init__(self, family, max_steps, suite, **kwargs):
        self.limit, self.scene = max_steps, object()
        self.raw = np.zeros(16, np.float64)
        self.steps = 0
    def __enter__(self): return self
    def __exit__(self, *args): pass
    def observation(self):
        state = np.zeros(13, np.float32)
        state[:3] = np.array([2., 1., 1.]) - self.raw[:3]
        state[3:6] = self.raw[10:13]
        state[12] = self.raw[2]
        return {'planner_due': self.steps % 8 == 0, 'timestamp': self.steps / 80.,
                'frame': np.full((224, 224, 3), self.steps // 8, np.uint8), 'state': state}
    def reset(self, seed):
        self.raw[:] = 0
        self.raw[2] = 1.
        self.steps = 0
        return self.observation()
    def step(self, action):
        self.raw[:3] += np.asarray(action[:3]) / 80.
        self.raw[10:13] = action[:3]
        self.steps += 1
        return self.observation(), 0, False, self.steps >= self.limit, {'success': False, 'steps': self.steps}


def plan(seed=800000, split='train', modes=('student',)):
    return {'version': data.PLAN_SCHEMA, 'episodes': [
        {'episode_id': f'{mode}-{seed + i}', 'seed': seed + i, 'family': 'orchard_rows',
         'mode': mode, 'reason': 'targeted_training_failure_variants'} for i, mode in enumerate(modes)]}


def collect(tmp_path, out, flight_plan=None, **kwargs):
    parent = tmp_path / 'parent.pt'
    if not parent.exists(): parent.write_bytes(b'fake immutable policy')
    return data.collect_dagger_dataset(tmp_path / out, flight_plan or plan(), parent,
        expected_parent_sha256=data.file_hash(parent), max_steps=41, max_seconds=60.,
        actor_factory=TinyActor, env_factory=TinyEnv, teacher_factory=TinyTeacher,
        device='test', _test_mode=True, **kwargs)


def arrays(path, episode):
    return {key: np.load(path.parent / episode[key]) for key in data.ARRAY_SPECS}


def test_student_behavior_and_causal_previous_interval_are_separate_from_teacher(tmp_path):
    TinyActor.seen_actions = []
    path = collect(tmp_path, 'student')
    manifest = data.validate_dagger_manifest(path)
    episode = manifest['episodes'][0]
    values = arrays(path, episode)
    assert episode['n'] == 6 and episode['allocated_rows'] == 6
    np.testing.assert_array_equal(values['action_counts'], [8, 8, 8, 8, 8, 1])
    assert np.all(values['behavior_actor'] == 0) and np.all(values['endpoint_masks'])
    assert not np.array_equal(values['targets'], values['behavior_waypoints'])
    assert np.all(TinyActor.seen_actions[0] == 0)
    previous = data.previous_interval_action9(values['executed_commands'], values['action_counts'], 1)
    np.testing.assert_allclose(previous[:4], values['executed_commands'][0].mean(axis=0))
    np.testing.assert_array_equal(previous[4:8], values['executed_commands'][0, -1])
    np.testing.assert_array_equal(previous, TinyActor.seen_actions[1])
    assert previous[8] == 1
    # Altering the current interval cannot alter the observation's action input.
    changed = values['executed_commands'].copy()
    changed[1] = 0
    np.testing.assert_array_equal(previous, data.previous_interval_action9(changed, values['action_counts'], 1))
    original = path.read_bytes()
    collect(tmp_path, 'student', resume=True)
    assert path.read_bytes() == original


def test_recovery_replays_exact_student_prefix_then_switches_once(tmp_path):
    source = collect(tmp_path, 'student')
    source_manifest = data.validate_dagger_manifest(source)
    parent = source_manifest['episodes'][0]
    selected = data.select_recovery_plan(source, max_episodes=1, before_failure_rows=2)
    assert selected['episodes'][0]['recovery_parent']['teacher_start_row'] == 3
    recovery = collect(tmp_path, 'recovery', selected)
    episode = data.validate_dagger_manifest(recovery)['episodes'][0]
    a, b = arrays(source, parent), arrays(recovery, episode)
    start = episode['teacher_start_row']
    for key in ('frames', 'states', 'timestamps'):
        np.testing.assert_array_equal(a[key][:start + 1], b[key][:start + 1])
    for key in ('behavior_waypoints', 'tracker_commands', 'executed_commands', 'action_start_timestamps', 'action_end_timestamps'):
        np.testing.assert_array_equal(a[key][:start], b[key][:start])
    assert not b['endpoint_masks'].any()  # Failed teacher suffix remains quarantined.
    assert b['expert_valid'].all()
    assert episode['excluded_teacher_failure_rows'] == episode['n'] - start
    assert episode['endpoint_exclusion_reason'] == 'failed_expert_recovery_pending_review'
    np.testing.assert_array_equal(b['behavior_actor'], [0, 0, 0, 1, 1, 1])
    assert episode['recovery_parent']['replay_verified'] is True
    assert episode['recovery_parent']['max_state_abs_error'] == 0
    assert episode['recovery_parent']['max_frame_abs_error'] == 0
    assert episode['recovery_parent']['max_timestamp_abs_error'] == 0


def test_recovery_rejects_replay_drift_and_parent_tamper(tmp_path, monkeypatch):
    source = collect(tmp_path, 'student')
    selected = data.select_recovery_plan(source, max_episodes=1, before_failure_rows=2)
    original = TinyEnv.observation
    def drift(env):
        result = original(env)
        result['state'][0] += .001
        return result
    monkeypatch.setattr(TinyEnv, 'observation', drift)
    with pytest.raises(ValueError, match='prefix replay states'):
        collect(tmp_path, 'bad-recovery', selected)
    monkeypatch.setattr(TinyEnv, 'observation', original)
    source.write_text(source.read_text() + '\n')
    with pytest.raises(ValueError, match='parent manifest SHA256'):
        collect(tmp_path, 'bad-parent', selected)


def test_reserved_scenes_mode_and_worker_guards(tmp_path):
    with pytest.raises(ValueError, match='reserved/diagnostic'):
        data.normalize_flight_plan(plan(seed=700000), 'train')
    with pytest.raises(ValueError, match='reserved/diagnostic'):
        data.normalize_flight_plan(plan(), 'train', reserved_seeds=[800000])
    with pytest.raises(ValueError, match='episode_id'):
        bad = plan(); bad['episodes'] *= 2
        data.normalize_flight_plan(bad, 'train')
    with pytest.raises(ValueError, match='one Studio MPS'):
        collect(tmp_path, 'workers', workers=2)
    source = collect(tmp_path, 'validation', plan(seed=900000), split='validation')
    with pytest.raises(ValueError, match='TRAIN'):
        data.select_recovery_plan(source)


def test_hashes_zero_padding_and_resume_source_identity_fail_closed(tmp_path, monkeypatch):
    path = collect(tmp_path, 'source')
    value = data.validate_dagger_manifest(path)
    episode = value['episodes'][0]
    commands = np.load(path.parent / episode['executed_commands'], mmap_mode='r+')
    commands[0, 0, 0] += .001
    commands.flush()
    with pytest.raises(ValueError, match='checksum'):
        data.validate_dagger_manifest(path)
    with pytest.raises(ValueError, match='checksum'):
        collect(tmp_path, 'source', resume=True)
    monkeypatch.setattr(data, 'source_identity', lambda: {'changed': 'source'})
    with pytest.raises(ValueError, match='configuration/source'):
        collect(tmp_path, 'source', resume=True)


def test_prefix_action_helper_rejects_incomplete_past_intervals():
    actions = np.zeros((2, 8, 4), np.float32)
    with pytest.raises(ValueError, match='incomplete'):
        data.previous_interval_action9(actions, np.array([7, 8], np.uint8), 1)
    with pytest.raises(IndexError):
        data.previous_interval_action9(actions, np.array([8, 8], np.uint8), 2)


def test_committed_flights_survive_bounded_resume_and_teacher_invalid_masks(tmp_path):
    class PartiallyInvalidTeacher(TinyTeacher):
        def waypoints(self, position):
            targets, _ = super().waypoints(position)
            valid = float(position[0]) < .001
            return targets, {'valid': valid, 'reason': 'route' if valid else 'unsafe_origin'}
    parent = tmp_path / 'parent.pt'; parent.write_bytes(b'fake immutable policy')
    options = dict(expected_parent_sha256=data.file_hash(parent), max_steps=41,
                   actor_factory=TinyActor, env_factory=TinyEnv, teacher_factory=PartiallyInvalidTeacher,
                   device='test', _test_mode=True)
    source = data.collect_dagger_dataset(tmp_path / 'partial', plan(modes=('student', 'expert')), parent,
                                       max_new_episodes=1, **options)
    first = json.loads(source.read_text())
    assert first['status'] == 'collecting' and len(first['episodes']) == 1
    raw_before = (source.parent / first['episodes'][0]['frames']).read_bytes()
    data.collect_dagger_dataset(tmp_path / 'partial', plan(modes=('student', 'expert')), parent,
                               resume=True, **options)
    value = data.validate_dagger_manifest(source)
    assert value['status'] == 'complete' and len(value['episodes']) == 2
    assert (source.parent / first['episodes'][0]['frames']).read_bytes() == raw_before
    observed = arrays(source, value['episodes'][0])
    np.testing.assert_array_equal(observed['endpoint_masks'], observed['expert_valid'])
    assert not observed['expert_valid'].all()


def test_quality_gate_binds_teacher_settings_code_and_simulator(tmp_path):
    sources = {'recovery_teacher.py': 'teacher-hash', **{name: name + '-hash' for name in (
        'planner_sim.py', 'scenes.py', 'scene_suite.py', 'outdoor_env.py')}}
    report = {'schema': 'recovery-teacher-quality-v1', 'status': 'complete', 'gate': {'accepted': True},
              'teacher_contract': 'canonical-v1', 'teacher_source_sha256': sources['recovery_teacher.py'],
              'teacher_settings': {'clearance': .35},
              'simulator_source_hashes': {k: v for k, v in sources.items() if k != 'recovery_teacher.py'}}
    path = tmp_path / 'quality.json'; path.write_text(json.dumps(report))
    data.validate_teacher_quality_report(path, data.file_hash(path), 'canonical-v1', sources)
    with pytest.raises(ValueError, match='settings'):
        data.validate_teacher_quality_report(path, data.file_hash(path), 'canonical-v1', sources, {'clearance': .4})
    with pytest.raises(ValueError, match='source'):
        data.validate_teacher_quality_report(path, data.file_hash(path), 'canonical-v1', {**sources, 'recovery_teacher.py': 'changed'})
    report['gate']['accepted'] = False
    path.write_text(json.dumps(report))
    with pytest.raises(ValueError, match='accepted gate'):
        data.validate_teacher_quality_report(path, data.file_hash(path), 'canonical-v1', sources)


def test_early_terminal_rows_are_zero_padded_and_multiple_recoveries_distinct(tmp_path):
    class EarlyEnv(TinyEnv):
        def step(self, action):
            obs, reward, term, trunc, info = super().step(action)
            return obs, reward, term, self.steps >= 9, info
    parent = tmp_path / 'parent.pt'; parent.write_bytes(b'fake immutable policy')
    path = data.collect_dagger_dataset(tmp_path / 'early', plan(), parent,
        expected_parent_sha256=data.file_hash(parent), max_steps=41,
        actor_factory=TinyActor, env_factory=EarlyEnv, teacher_factory=TinyTeacher,
        device='test', _test_mode=True)
    episode = data.validate_dagger_manifest(path)['episodes'][0]
    assert episode['n'] == 2 and episode['allocated_rows'] == 6
    for key, values in arrays(path, episode).items():
        assert np.all(values[2:] == 0), key
    long_path = data.collect_dagger_dataset(tmp_path / 'long', plan(seed=800001), parent,
        expected_parent_sha256=data.file_hash(parent), max_steps=321,
        actor_factory=TinyActor, env_factory=TinyEnv, teacher_factory=TinyTeacher,
        device='test', _test_mode=True)
    recovery = data.select_recovery_plan(long_path, max_episodes=2, max_forks_per_episode=2, before_failure_rows=10)
    assert len(recovery['episodes']) == 2
    assert len({e['episode_id'] for e in recovery['episodes']}) == 2
    assert len({e['seed'] for e in recovery['episodes']}) == 1
    assert len({e['recovery_parent']['teacher_start_row'] for e in recovery['episodes']}) == 2


def test_recovery_selection_moves_before_first_unsafe_not_terminal_offset(tmp_path):
    class BecomesUnsafeTeacher(TinyTeacher):
        def waypoints(self, position):
            targets, _ = super().waypoints(position)
            valid = float(position[0]) < .05
            return targets, {'valid': valid, 'reason': 'route' if valid else 'unsafe_origin'}
    parent = tmp_path / 'parent.pt'; parent.write_bytes(b'fake immutable policy')
    source = data.collect_dagger_dataset(tmp_path / 'unsafe-tail', plan(), parent,
        expected_parent_sha256=data.file_hash(parent), max_steps=801,
        actor_factory=TinyActor, env_factory=TinyEnv, teacher_factory=BecomesUnsafeTeacher,
        device='test', _test_mode=True)
    manifest = data.validate_dagger_manifest(source)
    episode = manifest['episodes'][0]
    values = arrays(source, episode)
    assert not values['expert_valid'][episode['n'] - 1 - 20]
    selected = data.select_recovery_plan(source, max_episodes=2, max_forks_per_episode=2)
    first_invalid = int(np.flatnonzero(~values['expert_valid'][:episode['n']])[0])
    for item in selected['episodes']:
        branch = item['recovery_parent']
        row = branch['teacher_start_row']
        assert 0 < row < first_invalid and values['expert_valid'][row]
        proof = branch['selection_evidence']
        assert proof['first_invalid_teacher_row'] == first_invalid
        assert proof['selected_teacher_valid'] is True
        assert proof['event_row'] <= first_invalid
        assert proof['source_expert_valid_sha256'] == episode['hashes']['expert_valid']
    # The raw failing episode and its invalid observations are unchanged.
    assert data.file_hash(source.parent / episode['expert_valid']) == episode['hashes']['expert_valid']


def test_recovery_selection_fails_without_any_safe_nonempty_prefix(tmp_path):
    class AlwaysUnsafeTeacher(TinyTeacher):
        def waypoints(self, position):
            targets, _ = super().waypoints(position)
            return targets, {'valid': False, 'reason': 'unsafe_origin'}
    parent = tmp_path / 'parent.pt'; parent.write_bytes(b'fake immutable policy')
    source = data.collect_dagger_dataset(tmp_path / 'unsafe', plan(), parent,
        expected_parent_sha256=data.file_hash(parent), max_steps=41,
        actor_factory=TinyActor, env_factory=TinyEnv, teacher_factory=AlwaysUnsafeTeacher,
        device='test', _test_mode=True)
    with pytest.raises(ValueError, match='no safe.*prefix'):
        data.select_recovery_plan(source)
    assert data.validate_dagger_manifest(source)['n'] == 6


def test_successful_teacher_recovery_uses_valid_suffix_endpoints(tmp_path):
    class SuccessAfterNegativeCommand(TinyEnv):
        def step(self, action):
            obs, reward, term, trunc, info = super().step(action)
            info['success'] = bool(trunc and action[0] < 0)
            return obs, reward, term, trunc, info
    parent = tmp_path / 'parent.pt'; parent.write_bytes(b'fake immutable policy')
    options = dict(expected_parent_sha256=data.file_hash(parent), max_steps=321,
        actor_factory=TinyActor, env_factory=SuccessAfterNegativeCommand, teacher_factory=TinyTeacher,
        device='test', _test_mode=True)
    source = data.collect_dagger_dataset(tmp_path / 'student', plan(), parent, **options)
    selected = data.select_recovery_plan(source, max_episodes=1)
    recovery = data.collect_dagger_dataset(tmp_path / 'success', selected, parent, **options)
    episode = data.validate_dagger_manifest(recovery)['episodes'][0]
    assert episode['outcome']['success']
    values = arrays(recovery, episode)
    start = episode['teacher_start_row']
    assert not values['endpoint_masks'][:start].any()
    assert values['endpoint_masks'][start:episode['n']].all()
    assert episode['excluded_teacher_failure_rows'] == 0
    assert episode['endpoint_exclusion_reason'] is None


def test_checkpoint_reservations_skip_integer_optimizer_state_keys():
    checkpoint = {'train_scene_seeds': [100001, 100002],
                  'optimizer': {'state': {0: {'step': 4, 'exp_avg': [1., 2.]},
                                          7: {'step': 3}}, 'param_groups': [{'params': [0, 7]}]},
                  'initialization': {'reserved_test_scene_seeds': [700000, 700119]},
                  'identity': {'dataset_plan': {'validation_scene_seeds': [500010]}}}
    assert data._checkpoint_reserved_seeds(checkpoint) == {100001, 100002, 700000, 700119, 500010}
