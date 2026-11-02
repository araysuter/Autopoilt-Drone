"""Recorded labels must refer to the camera/state before their command."""
import numpy as np
import pytest
from drone_nav.pipeline import collect
from drone_nav.sim import VisualDroneEnv


def test_dataset_temporal_alignment_and_episode_reset(tmp_path):
    output = tmp_path / 'recording.npz'
    collect(output, start_seed=1, episodes=2, max_steps=3)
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
