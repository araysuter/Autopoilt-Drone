import numpy as np
import pytest

from drone_nav import simulator_goal_velocity as sensor
from drone_nav import simulator_gps
from drone_nav.prepare_gps_dataset import digest


def test_projection_sign_and_target():
    zeros = np.zeros((5, 3))
    xyz = zeros.copy()
    xyz[:, 0] = [-1., 1., 0., -1e-7, 0.]
    xyz[-1, 2] = 1.
    yaw = np.array([0., np.pi/2, np.pi, -0.7, 0.])
    vel = zeros + [3., 4., 5.]
    np.testing.assert_allclose(sensor.features(xyz, yaw, vel, np.zeros(3)),
                               [[3, 4], [-3, -4], [0, 0], [.3, .4], [0, 0]], atol=1e-6)


def test_correction_history_exposure_parity_and_provenance(tmp_path):
    from drone_nav.real_slam_data import load_episode, signature

    n = 4
    times = np.arange(n)/20
    xyz = np.array([[0., 1., 1.], [1., 2., 1.], [2., 2., 1.], [3., 2., 1.]])
    yaw = np.array([.4, -.7, .9, -1.2])
    vel = np.array([[1., 2., 0.], [-1., 2., 0.], [3., 1., 0.], [-1., -1., 0.]])
    goal = np.array([3., 2., 1.])
    gps = simulator_gps.gps_features(xyz, yaw, vel, goal)
    # Intervening and terminal physics samples deliberately have unrelated values.
    physics = np.full((12*n+1, 20), 71.)
    pre = physics[:-1:12]
    pre[:, :3], pre[:, 9], pre[:, 10:13] = xyz, yaw, vel
    qa = tmp_path/'qa.npz'
    np.savez(qa, physics_state=physics, timestamps=times)
    path = tmp_path/'data.npz'
    states = np.zeros((n, 13), np.float32)
    actions = np.arange(n*3, dtype=np.float32).reshape(n, 3)/12
    np.savez_compressed(path, frames=np.zeros((n, 224, 224, 3), np.uint8), state=states,
                        slam_raster=np.zeros((n, 3, 224, 224), np.uint8), actions=actions,
                        timestamps=times, slam_status=['lost']*n, expert_mask=np.arange(n)>=2)
    row = dict(dataset_contract=simulator_gps.DATA_CONTRACT, gps_features=gps.tobytes(),
               qa_path=qa, qa_sha256=digest(qa), path=path, signature=signature(path),
               n=n, tracked_frames=0, takeover_step=2)
    before = row.copy()
    sensor.bind_velocity_records([row])
    assert row['takeover_step'] == 2
    episode = load_episode(row, map_size=96)
    live = np.array([sensor.append_state(simulator_gps.policy_state(states[i], gps[i]),
                     sensor.features(xyz[i], yaw[i], vel[i], goal)) for i in range(n)])
    np.testing.assert_array_equal(episode['state'].numpy(), live)
    np.testing.assert_array_equal(episode['actions'].numpy(), actions)
    from drone_nav import simulator_goal_history
    simulator_goal_history.bind_history_records([row])
    history_episode = load_episode(row, map_size=96)
    expected = (gps[:, [0, 1, 3, 4]] - gps[0, [0, 1, 3, 4]]) * 20 / np.maximum(1, np.arange(n))[:, None]
    np.testing.assert_allclose(history_episode['state'][:, 15:], expected, atol=2e-6)
    np.testing.assert_array_equal(history_episode['state'][:, :15], live)
    assert history_episode['state'][row['takeover_step'], 15:].abs().sum() > 0
    np.savez(qa, physics_state=physics, timestamps=times+.05)
    with pytest.raises(ValueError, match='archive identity'):
        sensor.bind_velocity_records([before])
    before['qa_sha256'] = digest(qa)
    with pytest.raises(ValueError, match='timeline'):
        sensor.bind_velocity_records([before])


def test_history_window_reset_and_bad_exposures():
    from drone_nav.simulator_goal_history import ExposureHistory

    gps = np.arange(45, dtype=np.float32).reshape(9, 5) ** 2
    history = ExposureHistory()
    actual = [history.update(i / 20, sample) for i, sample in enumerate(gps)]
    i = np.arange(len(gps))
    previous = np.maximum(i - 5, 0)
    expected = (gps - gps[previous]) * 20 / np.maximum(i - previous, 1)[:, None]
    np.testing.assert_allclose(actual, expected[:, [0, 1, 3, 4]])
    with pytest.raises(ValueError, match='timestamp'):
        history.update(1, gps[0])
    history = ExposureHistory()
    with pytest.raises(ValueError):
        history.update(0, np.full(5, np.nan))
    np.testing.assert_array_equal(history.update(0, gps[-1]), np.zeros(4))
