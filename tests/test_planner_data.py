"""Resident payload identity and interruption-safe episode collection."""
from concurrent.futures import ThreadPoolExecutor
import json
import threading
import time

import numpy as np
import pytest

from drone_nav import planner_data as data
from drone_nav.planner_sim import PLANNER_SETTINGS
from drone_nav.scene_suite import DIVERSE_FAMILIES


def manifest_fixture(tmp_path):
    records = []
    for seed, n in ((1, 2), (2, 1)):
        directory = tmp_path / f'grove-{seed}'
        directory.mkdir()
        frames = np.full((4, 224, 224, 3), seed, np.uint8)
        frames[n:] = 255  # Reserved rows must never enter the resident dataset.
        arrays = {'frames': frames,
                  'states': np.full((4, 13), seed, np.float32),
                  'targets': np.full((4, 3, 3), seed * .1, np.float32),
                  'timestamps': np.arange(4, dtype=np.float64) / 10}
        for key, values in arrays.items():
            np.save(directory / f'{key}.npy', values)
        records.append({'seed': seed, 'family': 'grove', 'scene_id': f'grove:{seed}', 'n': n,
                        **{key: f'{directory.name}/{key}.npy' for key in arrays},
                        'hashes': {key: data.file_hash(directory / f'{key}.npy') for key in arrays}})
    value = {'schema_version': data.SCHEMA_VERSION, 'contract': data.CONTRACT,
             'environment_metadata': PLANNER_SETTINGS, 'contract_hash': data.CONTRACT_HASH,
             'split': 'train', 'episodes': records, 'n': 3}
    path = tmp_path / 'manifest.json'
    path.write_text(json.dumps(value))
    return path


@pytest.mark.parametrize('cls', [data.ResidentPlannerDataset, data.CompressedResidentPlannerDataset])
def test_resident_only_valid_rows_lossless_and_batches_detached(tmp_path, cls):
    path = manifest_fixture(tmp_path)
    updates = []
    resident = cls(path, check_hashes=True, progress_callback=updates.append)
    mmap = data.PlannerDataset(path)
    assert len(resident) == 3 and resident._cache == {}
    assert updates[-1]['loaded_rows'] == 3
    for actual, expected in zip(resident.batch([2, 0, 2]), mmap.batch([2, 0, 2])):
        np.testing.assert_array_equal(actual, expected)
        assert actual.flags.c_contiguous
    assert resident[0][0].dtype == np.uint8
    changed = resident.batch([0])[0]
    changed[:] = 99
    assert resident[0][0][0, 0, 0] == 1
    if cls is data.ResidentPlannerDataset:
        assert resident.resident_bytes == data.estimate_resident_bytes(path)
        assert sum(array.nbytes for array in resident._resident) == resident.resident_bytes
    else:
        assert resident.resident_bytes < data.estimate_resident_bytes(path)
    with pytest.raises(IndexError):
        resident.batch([3])


def test_resident_budget_prevents_allocation(tmp_path, monkeypatch):
    path = manifest_fixture(tmp_path)
    called = []
    original = np.empty
    monkeypatch.setattr(np, 'empty', lambda *args, **kwargs: (called.append(args), original(*args, **kwargs))[1])
    with pytest.raises(MemoryError):
        data.ResidentPlannerDataset(path, max_ram_bytes=1)
    assert not called
    with pytest.raises(MemoryError):
        data.CompressedResidentPlannerDataset(path, max_ram_bytes=1000)


class TinyEnv:
    def __init__(self, family, max_steps, suite):
        self.limit, self.steps = max_steps, 0
    def __enter__(self):
        return self
    def __exit__(self, *args):
        pass
    def observation(self):
        return {'planner_due': self.steps % 8 == 0, 'timestamp': self.steps / 80,
                'frame': np.full((224, 224, 3), self.steps, np.uint8),
                'state': np.full(13, self.steps, np.float32)}
    def reset(self, seed):
        self.seed = seed
        return self.observation()
    def step(self, action):
        self.steps += 1
        return self.observation(), 0, False, self.steps >= self.limit, {'success': True, 'steps': self.steps}


class TinyTracker:
    def set_plan(self, labels, state):
        pass
    def action(self, state):
        return np.zeros(4)


def fake_sim(monkeypatch):
    monkeypatch.setattr(data, 'PlannerEnv', TinyEnv)
    monkeypatch.setattr(data, 'WaypointTracker', TinyTracker)
    monkeypatch.setattr(data, 'expert_waypoints', lambda env: np.full((3, 3), env.steps / 100, np.float32))


def test_balanced_collection_resume_identity_and_tamper(tmp_path, monkeypatch):
    fake_sim(monkeypatch)
    output = tmp_path / 'collection'
    options = dict(suite='diverse20-v1', episodes=20, start_seed=100000, max_steps=9, control_noise=0)
    path = data.collect_dataset(output, **options)
    original = path.read_bytes()
    manifest = data.validate_manifest(path)
    assert [row['seed'] for row in manifest['episodes']] == list(range(100000, 100020))
    assert {row['family'] for row in manifest['episodes']} == set(DIVERSE_FAMILIES)
    assert manifest['n'] == 40 and manifest['status'] == 'complete'
    data.collect_dataset(output, resume=True, **options)
    assert path.read_bytes() == original
    with pytest.raises(ValueError, match='configuration'):
        data.collect_dataset(output, resume=True, **{**options, 'control_noise': .01})
    with (output / manifest['episodes'][0]['frames']).open('ab') as stream:
        stream.write(b'tampered')
    with pytest.raises(ValueError, match='checksum'):
        data.collect_dataset(output, resume=True, **options)


def test_incomplete_episode_restarts_and_committed_episode_not_recollected(tmp_path, monkeypatch):
    fake_sim(monkeypatch)
    output = tmp_path / 'collection'
    options = dict(suite='diverse20-v1', episodes=20, start_seed=100000, max_steps=1)
    original = data._collect_episode_unlocked
    seen = []
    def interrupted(job):
        seen.append(job['item']['seed'])
        if len(seen) == 2:
            raise RuntimeError('interruption')
        return original(job)
    monkeypatch.setattr(data, '_collect_episode_unlocked', interrupted)
    with pytest.raises(RuntimeError, match='interruption'):
        data.collect_dataset(output, **options)
    with pytest.raises(ValueError, match='not complete'):
        data.validate_manifest(output)
    monkeypatch.setattr(data, '_collect_episode_unlocked', original)
    path = data.collect_dataset(output, resume=True, **options)
    assert len(data.validate_manifest(path)['episodes']) == 20


def test_corrective_labels_are_current_teacher_and_behavior_is_recorded(tmp_path, monkeypatch):
    fake_sim(monkeypatch)
    checkpoint = tmp_path / 'fake.pt'
    checkpoint.write_bytes(b'checkpoint')
    calls = []
    def student(checkpoint, frame, state, expected_hash, device='cpu'):
        calls.append((frame[0, 0, 0], state[0]))
        return np.zeros((3, 3), np.float32)
    monkeypatch.setattr(data, '_correction_predict', student)
    path = data.collect_dataset(tmp_path / 'corrective', suite='diverse20-v1', start_seed=100000,
                                episodes=40, max_steps=9, corrective_episodes=20,
                                correction_checkpoint=checkpoint, teacher_probability=0)
    manifest = data.validate_manifest(path)
    assert len(calls) == 40
    assert calls[:2] == [(0, 0), (8, 8)]
    assert [row['collection_mode'] for row in manifest['episodes']] == ['expert'] * 20 + ['corrective'] * 20
    for row in manifest['episodes'][20:]:
        assert row['student_plan_samples'] == 2 and row['teacher_plan_samples'] == 0
        np.testing.assert_allclose(np.load(path.parent / row['targets'])[:2, 0, 0], [0, .08])


def test_episode_lock_prevents_live_partial_replacement(tmp_path, monkeypatch):
    entered, release = threading.Event(), threading.Event()
    calls = []
    job = {'output': str(tmp_path), 'config': {'source_hashes': {}},
           'item': {'family': 'grove', 'seed': 100000}}
    done = tmp_path / 'done'
    monkeypatch.setattr(data, '_collection_sources', lambda: {})
    monkeypatch.setattr(data, '_resume_episode', lambda *args: {'reused': True} if done.exists() else None)
    def writer(job):
        calls.append(True)
        entered.set()
        assert release.wait(3)
        done.write_text('committed')
        return {'written': True}
    monkeypatch.setattr(data, '_collect_episode_unlocked', writer)
    with ThreadPoolExecutor(max_workers=2) as pool:
        first = pool.submit(data._collect_episode, job)
        assert entered.wait(2)
        second = pool.submit(data._collect_episode, job)
        time.sleep(.05)
        assert not second.done() and len(calls) == 1
        release.set()
        assert first.result(timeout=2) == {'written': True}
        assert second.result(timeout=2) == {'reused': True}


def explicit_plan(rows, **provenance):
    return {'version': 'planner-flight-plan-v1', 'provenance': provenance, 'episodes': rows}


def test_explicit_failed_flight_retains_invalid_observation_and_current_labels(tmp_path, monkeypatch):
    from drone_nav import planner_sim
    fake_sim(monkeypatch)
    checkpoint = tmp_path / 'fake.pt'
    checkpoint.write_bytes(b'checkpoint')
    calls = []
    def teacher(env):
        calls.append(('teacher', env.steps))
        return np.full((3, 3), env.steps / 100, np.float32), {
            'valid': env.steps == 0, 'reason': 'original_route' if env.steps == 0 else 'no_safe_route'}
    def student(checkpoint, frame, state, expected_hash, device='cpu'):
        calls.append(('student', int(state[0])))
        return np.zeros((3, 3), np.float32)
    class FailedEnv(TinyEnv):
        def step(self, action):
            obs, reward, terminated, truncated, info = super().step(action)
            info.update(success=False, collision=truncated)
            return obs, reward, terminated, truncated, info
    monkeypatch.setattr(data, 'PlannerEnv', FailedEnv)
    monkeypatch.setattr(planner_sim, 'expert_waypoints_with_status', teacher)
    monkeypatch.setattr(data, '_correction_predict', student)
    plan = explicit_plan([{'seed': 400002, 'family': DIVERSE_FAMILIES[2], 'mode': 'corrective',
                           'reason': 'weak_family', 'teacher_probability': 0}])
    options = dict(suite='diverse20-v1', max_steps=9, flight_plan=plan,
                   correction_checkpoint=checkpoint, teacher_probability=1)
    path = data.collect_dataset(tmp_path / 'corrective', **options)
    manifest = data.validate_manifest(path)
    row = manifest['episodes'][0]
    assert calls == [('teacher', 0), ('student', 0), ('teacher', 8), ('student', 8)]
    assert row['n'] == 2 and row['valid_expert_samples'] == row['invalid_expert_samples'] == 1
    assert row['student_plan_samples'] == 2 and row['outcome']['collision']
    np.testing.assert_array_equal(np.load(path.parent / row['expert_valid'])[:2], [True, False])
    np.testing.assert_array_equal(np.load(path.parent / row['timestamps'])[:2], [0, .1])
    assert np.load(path.parent / row['frames'])[1, 0, 0, 0] == 8
    assert manifest['n'] == len(data.PlannerDataset(path)) == 2
    original = path.read_bytes()
    data.collect_dataset(path.parent, resume=True, **options)
    assert path.read_bytes() == original and len(calls) == 4
    assert json.loads((path.parent / 'flight-plan.json').read_text()) == manifest['collection']['flight_plan']
    with pytest.raises(ValueError, match='configuration'):
        changed = json.loads(json.dumps(plan))
        changed['episodes'][0]['teacher_probability'] = .1
        data.collect_dataset(path.parent, resume=True, **{**options, 'flight_plan': changed})
    with (path.parent / row['expert_valid']).open('ab') as stream:
        stream.write(b'tampered')
    with pytest.raises(ValueError, match='checksum'):
        data.collect_dataset(path.parent, resume=True, **options)


def test_explicit_retired_test_promotions_and_future_holdout_are_separate():
    from drone_nav.collection_plan import normalize_plan
    item = {'seed': 300007, 'family': DIVERSE_FAMILIES[7], 'mode': 'corrective',
            'reason': 'retired_test_failure', 'retired_test': True, 'teacher_probability': 0}
    plan = explicit_plan([item], retired_test_seeds=[300007], retired_test_evaluation_sha256='a'*64)
    normalized = normalize_plan(plan, 'train', DIVERSE_FAMILIES)
    assert normalized['episodes'][0]['scene_perturbation'] is None
    with pytest.raises(ValueError, match='expert behavior'):
        normalize_plan(plan, 'validation', DIVERSE_FAMILIES)
    with pytest.raises(ValueError, match='SHA256'):
        normalize_plan(explicit_plan([item], retired_test_seeds=[300007]), 'train', DIVERSE_FAMILIES)
    fresh = {'seed': 600000, 'family': DIVERSE_FAMILIES[0], 'mode': 'expert', 'reason': 'fresh_holdout'}
    assert normalize_plan(explicit_plan([fresh]), 'test', DIVERSE_FAMILIES)
    with pytest.raises(ValueError, match='seeds'):
        normalize_plan(explicit_plan([fresh]), 'train', DIVERSE_FAMILIES)
    with pytest.raises(ValueError, match='duplicate'):
        normalize_plan(explicit_plan([fresh, fresh]), 'test', DIVERSE_FAMILIES)


def test_explicit_validation_has_validity_tracking_and_rejects_reserved_seed(tmp_path, monkeypatch):
    from drone_nav import planner_sim
    fake_sim(monkeypatch)
    monkeypatch.setattr(planner_sim, 'expert_waypoints_with_status', lambda env: (
        np.zeros((3, 3), np.float32), {'valid': True, 'reason': 'original_route'}))
    plan = explicit_plan([{'seed': 500000, 'family': DIVERSE_FAMILIES[0], 'mode': 'expert',
                           'reason': 'fresh_validation'}])
    path = data.collect_dataset(tmp_path / 'validation', suite='diverse20-v1', split='validation',
                                flight_plan=plan, max_steps=1)
    assert data.validate_manifest(path)['valid_expert_samples'] == 1
    with pytest.raises(ValueError, match='reserved'):
        data.collect_dataset(tmp_path / 'overlap', suite='diverse20-v1', split='validation',
                             flight_plan=plan, max_steps=1, disjoint_from=[path])
    assert not (tmp_path / 'overlap').exists()


def test_correction_device_rejects_invalid_unavailable_and_fallback(tmp_path, monkeypatch):
    import torch
    checkpoint = tmp_path / 'fake.pt'
    checkpoint.write_bytes(b'checkpoint')
    monkeypatch.setattr(torch.backends.mps, 'is_available', lambda: False)
    with pytest.raises(ValueError, match='cpu or mps'):
        data.collect_dataset(tmp_path / 'bad', correction_device='cuda')
    with pytest.raises(ValueError, match='checkpoint'):
        data.collect_dataset(tmp_path / 'unused', correction_device='mps')
    options = dict(suite='diverse20-v1', episodes=20, corrective_episodes=20,
                   start_seed=100000, correction_checkpoint=checkpoint, correction_device='mps')
    with pytest.raises(RuntimeError, match='no device fallback'):
        data.collect_dataset(tmp_path / 'unavailable', **options)
    assert not (tmp_path / 'unavailable').exists()
    monkeypatch.setenv('PYTORCH_ENABLE_MPS_FALLBACK', '1')
    with pytest.raises(ValueError, match='FALLBACK'):
        data.collect_dataset(tmp_path / 'fallback', **options)
    assert not (tmp_path / 'fallback').exists()


def test_correction_actor_device_hash_cache_and_deterministic_setup(tmp_path, monkeypatch):
    import sys
    import types
    import torch
    checkpoint = tmp_path / 'actor.pt'
    checkpoint.write_bytes(b'checkpoint')
    initialized, loaded, moved, observed, settings = [], [], [], [], []
    class TinyActor:
        def __init__(self, **kwargs):
            initialized.append(kwargs)
        def to(self, device):
            moved.append(device)
            return self
        def eval(self):
            return self
        def __call__(self, frame, state):
            observed.append((frame.shape, state.shape))
            return torch.zeros((1, 3, 3))
    module = types.ModuleType('drone_nav.planner_model')
    module.MobileNetWaypointPlanner = TinyActor
    module.load_planner_state = lambda model, saved: loaded.append(saved)
    monkeypatch.setitem(sys.modules, 'drone_nav.planner_model', module)
    monkeypatch.setattr(data, '_CORRECTION_MODEL', None)
    monkeypatch.setattr(data, '_CORRECTION_PATH', None)
    monkeypatch.setattr(torch, 'load', lambda *args, **kwargs: {'config': {'fine_tune_blocks': 4}})
    monkeypatch.setattr(torch.backends.mps, 'is_available', lambda: True)
    monkeypatch.delenv('PYTORCH_ENABLE_MPS_FALLBACK', raising=False)
    monkeypatch.setattr(torch, 'set_num_threads', lambda value: settings.append(('threads', value)))
    monkeypatch.setattr(torch, 'manual_seed', lambda value: settings.append(('seed', value)))
    monkeypatch.setattr(torch, 'use_deterministic_algorithms', lambda value: settings.append(('deterministic', value)))
    original_to = torch.Tensor.to
    def fake_to(tensor, device, *args, **kwargs):
        return tensor if device == 'mps' else original_to(tensor, device, *args, **kwargs)
    monkeypatch.setattr(torch.Tensor, 'to', fake_to)
    frame, state = np.zeros((224, 224, 3), np.uint8), np.zeros(13, np.float32)
    digest = data.file_hash(checkpoint)
    for device in ('cpu', 'cpu', 'mps', 'mps', 'cpu'):
        result = data._correction_predict(str(checkpoint), frame, state, digest, device=device)
        assert result.shape == (3, 3)
    assert moved == ['cpu', 'mps', 'cpu']
    assert len(initialized) == len(loaded) == 3 and len(observed) == 5
    assert initialized == [{'pretrained': False, 'fine_tune_blocks': 4}] * 3
    assert settings == [('threads', 2), ('seed', 0), ('deterministic', True)] * 3
    with pytest.raises(ValueError, match='checkpoint changed'):
        data._correction_predict(str(checkpoint), frame, state, 'f'*64, device='cpu')


def test_explicit_mps_actor_provenance_and_device_change_cannot_resume(tmp_path, monkeypatch):
    import torch
    from drone_nav import planner_sim
    fake_sim(monkeypatch)
    monkeypatch.setattr(torch.backends.mps, 'is_available', lambda: True)
    monkeypatch.delenv('PYTORCH_ENABLE_MPS_FALLBACK', raising=False)
    monkeypatch.setattr(planner_sim, 'expert_waypoints_with_status', lambda env: (
        np.zeros((3, 3), np.float32), {'valid': True, 'reason': 'original_route'}))
    calls = []
    def actor(checkpoint, frame, state, expected_hash, device='cpu'):
        calls.append(device)
        return np.zeros((3, 3), np.float32)
    monkeypatch.setattr(data, '_correction_predict', actor)
    checkpoint = tmp_path / 'fake.pt'
    checkpoint.write_bytes(b'checkpoint')
    plan = explicit_plan([{'seed': 400005, 'family': DIVERSE_FAMILIES[5], 'mode': 'corrective',
                           'reason': 'weak_family', 'teacher_probability': 0}])
    options = dict(suite='diverse20-v1', max_steps=9, flight_plan=plan,
                   correction_checkpoint=checkpoint, correction_device='mps')
    path = data.collect_dataset(tmp_path / 'mps', **options)
    manifest = data.validate_manifest(path)
    assert calls == ['mps', 'mps']
    settings = manifest['collection']['correction_actor_settings']
    assert settings['device'] == manifest['corrective_actor_device'] == 'mps'
    assert settings['torch_intraop_threads'] == 2 and settings['torch_seed'] == 0
    assert settings['deterministic_algorithms'] is True and settings['mps_fallback'] is False
    assert manifest['episodes'][0]['corrective_actor_settings'] == manifest['corrective_actor_settings'] == settings
    original = path.read_bytes()
    data.collect_dataset(path.parent, resume=True, **options)
    assert path.read_bytes() == original and calls == ['mps', 'mps']
    with pytest.raises(ValueError, match='configuration'):
        data.collect_dataset(path.parent, resume=True, **{**options, 'correction_device': 'cpu'})
    changed = json.loads(path.read_text())
    changed['episodes'][0]['corrective_actor_device'] = 'cpu'
    path.write_text(json.dumps(changed))
    with pytest.raises(ValueError, match='actor provenance'):
        data.validate_manifest(path)


def test_runtime_collection_cap_preserves_full_plan_and_partial_resume_identity(tmp_path, monkeypatch):
    from drone_nav import planner_sim
    fake_sim(monkeypatch)
    seen = []
    def teacher(env):
        seen.append(env.seed)
        return np.zeros((3, 3), np.float32), {'valid': True, 'reason': 'original_route'}
    monkeypatch.setattr(planner_sim, 'expert_waypoints_with_status', teacher)
    plan = explicit_plan([{'seed': 500010+i, 'family': DIVERSE_FAMILIES[i], 'mode': 'expert',
                           'reason': 'fresh_validation'} for i in range(3)])
    options = dict(suite='diverse20-v1', split='validation', max_steps=1, flight_plan=plan)
    path = data.collect_dataset(tmp_path / 'staged', max_new_episodes=1, **options)
    partial = json.loads(path.read_text())
    config_bytes = (path.parent / 'collection.json').read_bytes()
    plan_bytes = (path.parent / 'flight-plan.json').read_bytes()
    assert partial['status'] == 'collecting' and len(partial['episodes']) == 1
    assert partial['requested_episodes'] == partial['collection']['episodes'] == 3
    assert len(partial['collection']['flight_plan']['episodes']) == 3
    assert 'max_new_episodes' not in partial['collection']
    with pytest.raises(ValueError, match='not complete'):
        data.validate_manifest(path)
    data.collect_dataset(path.parent, resume=True, max_new_episodes=1, **options)
    assert json.loads(path.read_text())['status'] == 'collecting'
    assert len(json.loads(path.read_text())['episodes']) == 2
    assert (path.parent / 'collection.json').read_bytes() == config_bytes
    data.collect_dataset(path.parent, resume=True, **options)
    complete = data.validate_manifest(path)
    assert complete['status'] == 'complete' and len(complete['episodes']) == 3
    assert complete['collection_config_hash'] == partial['collection_config_hash']
    assert seen == [500010, 500011, 500012]
    assert (path.parent / 'collection.json').read_bytes() == config_bytes
    assert (path.parent / 'flight-plan.json').read_bytes() == plan_bytes


@pytest.mark.parametrize('cap', [0, -1, True, 1.5])
def test_invalid_runtime_collection_cap_rejected_before_output_creation(tmp_path, cap):
    with pytest.raises(ValueError, match='positive integer'):
        data.collect_dataset(tmp_path / 'bad', suite='diverse20-v1', max_new_episodes=cap)
    assert not (tmp_path / 'bad').exists()
