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
    def student(checkpoint, frame, state, expected_hash):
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
