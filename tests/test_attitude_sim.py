"""New contract gates: units, physical response, and true20Hz transitions."""
import numpy as np
import pytest
from drone_nav.attitude_contract import physical_action, normalized_action
from drone_nav.attitude_collection import flight_plan, TRAIN_SEEDS, VALIDATION_SEEDS


def test_units_and_reserved_episodic_splits():
    np.testing.assert_allclose(physical_action([-1,1,1,0]), [-.35,.35,1,.5])
    np.testing.assert_allclose(normalized_action([0,0,0,.44444444]), [0,0,0,-.11111112])
    assert set(TRAIN_SEEDS).isdisjoint(VALIDATION_SEEDS)
    train = flight_plan('train', [])
    assert len(train) == 120 and len({v['family'] for v in train}) == 20
    assert len(flight_plan('validation', [])) == 30
    with pytest.raises(ValueError, match='overlaps'):
        flight_plan('train', [TRAIN_SEEDS[0]])


def test_real_hover_and_response_and_applied_control():
    pytest.importorskip('pybullet')
    from drone_nav.attitude_sim import AttitudeEnv
    with AttitudeEnv(initial_position_jitter=0, initial_yaw_jitter=0, max_steps=100) as env:
        obs = env.reset(seed=1100000)
        hover = normalized_action([0,0,0,env.hover_fraction])
        np.testing.assert_array_equal(obs['previous_action'], hover)
        for _ in range(20):
            obs,_,term,trunc,info = env.step(hover)
            assert info['physics_ticks'] == 12
            assert obs['timestamp'] == obs['frame_timestamp']
            assert not term and not trunc
        assert obs['timestamp'] == 1.
        assert abs(env.raw[2]-1.) < 1e-5
        assert obs['frame'].shape == (224,224,3)
        for _ in range(5):
            obs,_,_,_,info = env.step(normalized_action([.12,0,0,env.hover_fraction]))
        assert env.raw[7] > .08
        assert env.raw[11] < 0
        np.testing.assert_array_equal(obs['previous_action'], info['applied_action'])
        assert len(info['motor_rpm']) == 12
        with pytest.raises(ValueError):
            env.step([float('nan')]*4)


def test_real_episode_arrays_are_causal(tmp_path):
    pytest.importorskip('pybullet')
    import json
    import shutil
    from pathlib import Path
    import drone_nav.attitude_collection as collection
    from drone_nav.attitude_sim import AttitudeEnv
    from drone_nav.attitude_contract import CONTRACT, DATASET_CONTRACT
    with AttitudeEnv(max_steps=3) as env:
        env.reset(seed=1100000)
        arrays, outcome = collection._episode_arrays(env)
        settings = env.settings()
    np.testing.assert_array_equal(arrays['previous_actions'][1:], arrays['actions'][:-1])
    np.testing.assert_array_equal(arrays['frame_timestamps'], arrays['timestamps'])
    assert len(arrays['state']) == 3 and arrays['terminal'].tolist() == [False, False, True]
    item = collection.flight_plan('train', [])[0]
    directory = tmp_path/item['episode_id']
    directory.mkdir()
    np.savez_compressed(directory/'arrays.npz', **arrays)
    record = {**item, 'directory': item['episode_id'], 'split': 'train', 'n': 3,
              'outcome': outcome, 'files': {'arrays.npz': {'sha256': collection.file_hash(directory/'arrays.npz'),
                    'bytes': (directory/'arrays.npz').stat().st_size}},
              'arrays': {key: {'shape': list(a.shape), 'dtype': str(a.dtype)} for key,a in arrays.items()}}
    collection.atomic_json(directory/'episode.json', record)
    snapshots = tmp_path/'source-snapshot'
    snapshots.mkdir()
    for name in collection.SOURCE_FILES:
        shutil.copyfile(Path(collection.__file__).parent/name, snapshots/name)
    value = {'contract': CONTRACT, 'dataset_contract': DATASET_CONTRACT, 'split': 'train',
             'status': 'collecting', 'collection': {'flight_plan': collection.flight_plan('train', []),
             'reserved_scene_seeds': []}, 'source_hashes': collection.source_identity(),
             'environment': settings, 'episodes': [record], 'n': 3}
    collection.atomic_json(tmp_path/'manifest.json', value)
    assert collection.inspect_completed_dataset(tmp_path, require_complete=False)['n'] == 3
    # A causally wrong previous-action sequence must fail even after updating
    # byte hashes, so hash verification alone cannot bless malformed examples.
    arrays['previous_actions'][1] = np.ones(4)
    np.savez_compressed(directory/'arrays.npz', **arrays)
    record['files']['arrays.npz']['sha256'] = collection.file_hash(directory/'arrays.npz')
    collection.atomic_json(directory/'episode.json', record)
    collection.atomic_json(tmp_path/'manifest.json', value)
    with pytest.raises(ValueError, match='causality'):
        collection.inspect_completed_dataset(tmp_path, require_complete=False)
