"""Recorded labels must refer to the camera/state before their command."""
import numpy as np
import pytest
from drone_nav.pipeline import collect
from drone_nav.sim import VisualDroneEnv
from drone_nav.environments import environment_family, make_environment


def test_dataset_temporal_alignment_and_episode_reset(tmp_path):
    output = tmp_path / 'recording.npz'
    manifest = collect(output, start_seed=1, episodes=2, max_steps=3)
    assert manifest['environment'] == 'wall'
    assert manifest['environment_families'] == ['wall']
    assert manifest['scene_version'] == 'wall-attached-v2-stateless-teacher'
    with np.load(output) as data, VisualDroneEnv(max_steps=3) as env:
        for seed in (1,2):
            obs = env.reset(seed)
            for step in range(3):
                row=(seed-1)*3+step
                action=env.teacher_action()
                np.testing.assert_array_equal(data['frames'][row],obs['frames'])
                np.testing.assert_array_equal(data['state'][row],obs['state'])
                np.testing.assert_array_equal(data['actions'][row],action)
                np.testing.assert_array_equal(data['frame_times'][row],obs['frame_times'])
                assert data['timestamps'][row] == obs['timestamp']
                assert data['scene_seeds'][row] == seed
                obs,*_ = env.step(action)
    with pytest.raises(ValueError,match='overwrite'):
        collect(output,1,1,1)
    with pytest.raises(ValueError,match='.npz'):
        collect(tmp_path/'recording',1,1,1)


def test_corrective_rollout_records_teacher_not_executed_student(tmp_path, monkeypatch):
    import torch
    from drone_nav.model import NavigationPolicy
    checkpoint=tmp_path/'policy.pt'
    torch.save({'model':NavigationPolicy().state_dict()},checkpoint)
    original=VisualDroneEnv.step
    expected=[]
    executed=[]
    def spy(env,action):
        expected.append(env.teacher_action().copy())
        executed.append(np.asarray(action).copy())
        return original(env,action)
    monkeypatch.setattr(VisualDroneEnv,'step',spy)
    output=tmp_path/'correction.npz'
    collect(output,1,1,3,initial_position_jitter=.2,initial_yaw_jitter=.15,
            action_noise=.08,policy=checkpoint,teacher_probability=0.)
    with np.load(output) as data:
        np.testing.assert_array_equal(data['actions'],expected)
        assert not np.allclose(data['actions'],executed)
        assert data['timestamps'][0] == 0
        np.testing.assert_array_equal(data['frame_times'][0],np.zeros(4))


@pytest.mark.parametrize('environment', ['grove', 'yard', 'slalom', 'mixed'])
def test_outdoor_collection_preserves_observations_and_records_scene_provenance(tmp_path, environment):
    """Dispatch uses the same scene for camera, state, and privileged labels."""
    output = tmp_path / f'{environment}.npz'
    manifest = collect(output, start_seed=6, episodes=3, max_steps=2, environment=environment)
    assert manifest['environment'] == environment
    assert manifest['scene_version'] == 'outdoor-v1'
    assert manifest['simulator_commit'] == manifest['simulator_dependency_commit']
    expected_families = [environment_family(environment, seed) for seed in range(6, 9)]
    assert [row['family'] for row in manifest['episodes_summary']] == expected_families
    assert manifest['environment_families'] == sorted(set(expected_families))
    with np.load(output, allow_pickle=False) as data:
        # Family/route/geometry are provenance only, never additional student inputs.
        assert set(data.files) == {'frames', 'state', 'actions', 'scene_seeds',
                                   'timestamps', 'frame_times', 'episode_steps'}
        assert data['frames'].shape == (6, 4, 96, 96, 3)
        assert data['state'].shape == (6, 13)
        assert data['actions'].shape == (6, 4)
        for episode, seed in enumerate(range(6, 9)):
            with make_environment(environment, seed, max_steps=2) as env:
                obs = env.reset(seed)
                for step in range(2):
                    row = episode * 2 + step
                    action = env.teacher_action()
                    for key in ('frames', 'state', 'frame_times'):
                        np.testing.assert_array_equal(data[key][row], obs[key])
                    np.testing.assert_array_equal(data['actions'][row], action)
                    obs, *_ = env.step(action)


@pytest.mark.parametrize('teacher', [True, False])
def test_mixed_evaluation_records_all_families_and_policy_modes(tmp_path, teacher):
    import torch
    from drone_nav.model import NavigationPolicy
    from drone_nav.pipeline import evaluate
    checkpoint = None
    if not teacher:
        checkpoint = tmp_path / 'untrained.pt'
        torch.save({'model': NavigationPolicy().state_dict()}, checkpoint)
    result = evaluate(checkpoint, start_seed=30000, episodes=3, max_steps=1,
                      output=tmp_path / 'evaluation.json', teacher=teacher, environment='mixed')
    assert result['environment'] == 'mixed'
    assert result['environment_families'] == ['grove', 'slalom', 'yard']
    assert result['evaluation_kind'] == ('simulator_teacher_preview' if teacher
                                        else 'simulator_learned_policy_replay')
    expected_modes = ('teacher',) if teacher else ('normal', 'blank', 'shuffle')
    assert set(result['summary']) == set(expected_modes)
    assert set(result['summary_by_family']) == {'grove', 'yard', 'slalom'}
    for mode in expected_modes:
        records = [row for row in result['episodes'] if row['mode'] == mode]
        assert [row['seed'] for row in records] == [30000, 30001, 30002]
        assert [row['family'] for row in records] == ['grove', 'yard', 'slalom']
        for row in records:
            family_summary = result['summary_by_family'][row['family']]
            assert set(family_summary) == set(expected_modes)
            assert set(family_summary[mode]) == set(result['summary'][mode])
            for key, value in family_summary[mode].items():
                assert value == pytest.approx(float(row[key]))


def test_environment_selection_is_deterministic_and_rejects_unknown_family(tmp_path):
    assert [environment_family('mixed', seed) for seed in range(6)] == [
        'grove', 'yard', 'slalom', 'grove', 'yard', 'slalom']
    with pytest.raises(ValueError, match='Unknown environment'):
        collect(tmp_path / 'invalid.npz', 0, 1, 1, environment='unknown')
    assert not (tmp_path / 'invalid.npz').exists()


@pytest.mark.parametrize('command', ['collect', 'evaluate'])
def test_environment_cli_dispatch(monkeypatch, tmp_path, command):
    from drone_nav import pipeline
    calls = []
    monkeypatch.setattr(pipeline, command, lambda **kwargs: calls.append(kwargs))
    arguments = [command, '--output', str(tmp_path / 'result'), '--environment', 'mixed']
    if command == 'evaluate':
        arguments.append('--teacher')
    assert pipeline.main(arguments) == 0
    assert calls[0]['environment'] == 'mixed'
