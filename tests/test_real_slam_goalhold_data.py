import numpy as np
import pytest
import torch

from drone_nav.real_slam_data import signature
from drone_nav.real_slam_goalhold_data import verify_goalhold_evidence, verify_goalhold_manifest
from drone_nav.real_slam_training import GOALHOLD_TRAINER_CONTRACT, checkpoint_identity, episode_critical_mask, labeled_episodes


def held_episode(tmp_path, *, goal_x=0., terminal_distance=.10, terminal_speed=.03, early_counter=0, launch_velocity=0., launch_yaw=0.):
    n = 24
    data, qa = tmp_path / 'data.npz', tmp_path / 'qa.npz'
    times = np.arange(n, dtype=np.float64) / 20
    physics = np.zeros((n * 12 + 1, 20), np.float64)
    physics[:, 2] = 1.
    physics[:, 0] = goal_x + terminal_distance
    physics[:4*12+1, 0] = goal_x + .5
    physics[0, 10] = launch_velocity
    physics[0, 9] = launch_yaw
    physics[4*12+1:, 10] = terminal_speed
    distance = np.linalg.norm(physics[12::12, :3] - np.array([goal_x, 0., 1.]), axis=1)
    speed = np.linalg.norm(physics[12::12, 10:12], axis=1)
    hold = np.r_[early_counter, 0, 0, 0, np.arange(1, 21)].astype(np.int16)
    np.savez(data, timestamps=times)
    np.savez(qa, timestamps=times, physics_state=physics, goal_hold_steps=hold, goal_distance_m=distance,
             horizontal_speed_m_s=speed, smoothed_xy=np.array([[-2., 0.], [goal_x, 0.]]))
    row = dict(route_id='test-route', path=data, qa_path=qa, signature=signature(data), qa_signature=signature(qa),
               n=n, old_prefix_controls=4, extension_controls=20, goal_hold_steps=20,
               goal_radius_m=.22, goal_distance_m=distance[-1], terminal_hold_max_distance_m=distance[-20:].max(),
               terminal_hold_max_speed_m_s=speed[-20:].max(), required_clearance_m=.4, altitude_range_m=[1., 1.],
               original_capture=dict(manifest_sha256='a'*64, data_sha256='b'*64, qa_sha256='c'*64),
               physics_qualified=True, collision=False, out_of_bounds=False)
    route = dict(goal=[goal_x, 0.], start=[goal_x + .5, 0.], radius=.4)
    if launch_velocity or launch_yaw:
        route['initialScenario'] = dict(position_world_xyz=[goal_x + .5, 0., 1.],
                                        velocity_world_xyz=[launch_velocity, 0., 0.],
                                        angular_velocity_world_xyz=[0., 0., 0.], yaw=launch_yaw)
    return row, route


def test_stopped_hold_matches_approved_goal_and_physics(tmp_path):
    row, route = held_episode(tmp_path)
    assert verify_goalhold_evidence(row, route=route) is False
    with pytest.raises(ValueError, match='post-control physics'):
        verify_goalhold_evidence(row, route=dict(route, goal=[.15, 0.]))
    row, route = held_episode(tmp_path, early_counter=1)
    with pytest.raises(ValueError, match='control sequence'):
        verify_goalhold_evidence(row, route=route)


@pytest.mark.parametrize('change', [dict(terminal_speed=.08), dict(terminal_distance=.22)])
def test_goal_hold_uses_strict_historical_bounds(tmp_path, change):
    row, route = held_episode(tmp_path, **change)
    with pytest.raises(ValueError, match='hold contract'):
        verify_goalhold_evidence(row, route=route)


def test_v2_identity_does_not_admit_v1_or_cross_arm_resume():
    current = dict(trainer_contract=GOALHOLD_TRAINER_CONTRACT, map_size=96,
                   source_sha256={'real_slam_training.py': 'new'}, manifests={'train': 'held'})
    assert checkpoint_identity(dict(identity=current, epoch=1), current) == current
    for prior in (dict(current, map_size=224), dict(current, trainer_contract='v1'),
                  dict(current, manifests={'train': 'old'})):
        with pytest.raises(ValueError, match='Stopped-goal checkpoint'):
            checkpoint_identity(dict(identity=prior, epoch=1), current)


def test_hold_manifest_rejects_changed_task():
    verify_goalhold_manifest({'goal_hold': {'goal_radius_m': .22, 'horizontal_speed_m_s': .08,
                                           'consecutive_controls': 20}})
    with pytest.raises(ValueError, match='historical Full60'):
        verify_goalhold_manifest({'goal_hold': {'goal_radius_m': .22, 'horizontal_speed_m_s': .08,
                                               'consecutive_controls': 19}})


@pytest.mark.parametrize('motion', [dict(launch_velocity=.2), dict(launch_yaw=.2)])
def test_launch_motion_controls_only_the_v2_disturbance_prefix(tmp_path, motion):
    row, route = held_episode(tmp_path, **motion)
    assert verify_goalhold_evidence(row, route=route) is True
    with pytest.raises(ValueError, match='reviewed provenance'):
        verify_goalhold_evidence(row, route=dict(route, initialScenario={}))
    actions = torch.zeros(100, 3)
    actions[:, 0] = .8
    actions[-1, 1] = .3
    episode = dict(actions=actions)
    stationary = dict(scenario='repair', disturbed_launch=False)
    moving = dict(scenario='repair', disturbed_launch=True)
    legacy = dict(scenario='repair')
    assert episode_critical_mask(episode, stationary).sum().item() == 1
    assert episode_critical_mask(episode, moving).sum().item() == 82
    assert torch.equal(episode_critical_mask(episode, legacy), episode_critical_mask(episode, moving))
    assert torch.equal(labeled_episodes([dict(episode)], [stationary])[0]['critical'],
                       episode_critical_mask(episode, stationary))
