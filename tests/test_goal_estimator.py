"""Analytic simulator sensor fixtures exercise the same shared-library boundary as training."""
import math
from types import SimpleNamespace

import numpy as np
import pytest

from drone_nav.goal_estimator import GoalEstimator


def state(ax=0., yaw_rate=0.):
    s = np.zeros(13)
    s[3:6] = [ax, 0., 9.8]
    s[11] = yaw_rate
    return s


def test_absent_pose_suppresses_unobservable_goal_even_with_heading_motion():
    est = GoalEstimator([2., 0., 1.])
    assert np.array_equal(est.update(0., state()), [2., 0., 1., 1.])
    for i in range(1, 21):
        result = est.update(i/20., state(yaw_rate=math.pi/2))
    np.testing.assert_array_equal(result, [0., 0., 0., 0.])
    with pytest.raises(ValueError):
        est.update(1., state())


def test_unknown_launch_velocity_scale_rotated_map_and_lineage():
    est = GoalEstimator([6., 0., 0.], camera_pitch_deg=0.)
    mount = np.array([[0., 0., 1.], [-1., 0., 0.], [0., -1., 0.]])
    rotation = np.array([[0., 1., 0.], [0., 0., 1.], [1., 0., 0.]])
    velocity = .35
    x = 0.
    for i in range(81):
        t = i/20.
        a = .8 if i <= 32 else -.8
        if i:
            x += velocity*.05 + .5*a*.05**2
            velocity += a*.05
        lineage = int(i >= 48)
        axes = rotation if not lineage else rotation.T
        units = 3. if not lineage else .45
        p = units * (axes @ np.array([x, 0., 0.])) + (2. if lineage else -5.)
        frame = SimpleNamespace(position=p, rotation=axes @ mount, map_lineage=lineage)
        sample = state(a)
        sample[:3] = [30., 20., 1.]  # Post-launch mission/state slots cannot move the target.
        result = est.update_state(t, sample, frame)
        if i in (28, 78):
            assert result[8] == 1.
            np.testing.assert_allclose(result[:3], [6.-x, 0., 0.], atol=.025)
            assert result[12] == pytest.approx(np.linalg.norm(result[:3]))
        if i == 48:
            assert result[8] == 0.


def test_constant_velocity_has_no_observable_monocular_metric_scale():
    est = GoalEstimator([3., 1., 0.])
    for i in range(60):
        frame = SimpleNamespace(position=np.array([0., 0., i*.1]), rotation=np.eye(3), map_lineage=0)
        result = est.update(i/20., state(), frame)
    assert result[3] == 0.


def test_metric_pose_translation_heading_and_invalid_mask():
    from drone_nav.goal_estimator import metric_goal, state_with_goal
    goal = metric_goal([3., 6., 2.], [2., 4., -.5], math.pi/2, True)
    np.testing.assert_allclose(goal, [2., -1., 2.5, 1.], atol=1e-6)
    out = state_with_goal(state(), goal)
    assert out[8] == 1.
    assert out[12] == pytest.approx(np.linalg.norm(goal[:3]))
    np.testing.assert_array_equal(metric_goal([3., 6., 2.], None, None, False), np.zeros(4))


def test_late_relative_pose_cannot_recover_an_unknown_launch_displacement():
    est = GoalEstimator([4., 3., 0.], camera_pitch_deg=0.)
    mount = np.array([[0., 0., 1.], [-1., 0., 0.], [0., -1., 0.]])
    for i in range(62):
        t = i/20.
        pose = None if i < 20 else SimpleNamespace(
            position=np.array([.4*t*t, 0., 0.]), rotation=mount, map_lineage=0)
        result = est.update(t, state(.8), pose)
        if i:
            np.testing.assert_array_equal(result, np.zeros(4))


def test_launch_clearance_uses_first_mission_height_and_rendered_plane():
    from drone_nav.goal_estimator import ground_launch_height
    assert ground_launch_height([7., -2., 0.]) == pytest.approx(.997)
    assert ground_launch_height([7., -2., -.1]) == pytest.approx(1.097)
    assert ground_launch_height([7., -2., .1]) == pytest.approx(.897)
    with pytest.raises(ValueError):
        ground_launch_height([1., 0., 2.])


def test_ground_aided_registration_uses_stella_motion_rotation_and_resets():
    from drone_nav.goal_estimator import GroundAidedRegistration
    reg = GroundAidedRegistration([4., 2., 0.], 0., [.06, 0., .025])
    mount = np.array([[0., 0., 1.], [-1., 0., 0.], [0., -1., 0.]])
    axes = np.array([[0., 1., 0.], [0., 0., 1.], [1., 0., 0.]])
    for i in range(20):
        t = i/20
        x, yaw = .7*t, .3*t
        rot = np.array([[np.cos(yaw), -np.sin(yaw), 0.],
                        [np.sin(yaw), np.cos(yaw), 0.], [0., 0., 1.]])
        cam = np.array([x, 0., 0.]) + rot @ [.06, 0., .025]
        pose = SimpleNamespace(position=axes @ cam * 3.7 + 8., rotation=axes @ rot @ mount,
                               map_lineage=0)
        # Missing current ground estimate exposes the actual contribution from Stella.
        ground = None if i >= 16 else [x, 0., 0., yaw]
        goal = reg.update(t, [0., 0.], ground, pose)
        assert reg.source == ('ground-only' if i < 11 else 'stella-metric')
        np.testing.assert_allclose(goal[:3], rot.T @ [4.-x, 2., 0.], atol=1e-6)
    pose.map_lineage = 1
    pose.position += 200.
    reg.update(1., [0., 0.], [x, 0., 0., yaw], pose)
    assert reg.source == 'ground-only'
    reg.update(1.05, [0., 0.], None, None)
    assert reg.source == 'unavailable'


def test_ground_aided_registration_rejects_false_scale_and_map_jump():
    from drone_nav.goal_estimator import GroundAidedRegistration
    reg = GroundAidedRegistration([4., 0., 0.], 0., [0., 0., 0.])
    mount = np.array([[0., 0., 1.], [-1., 0., 0.], [0., -1., 0.]])
    for i in range(16):
        # A perpendicular ground trajectory cannot calibrate the map scale.
        p = SimpleNamespace(position=[i/20., 0., 0.], rotation=mount, map_lineage=0)
        reg.update(i/20., [0., 0.], [0., i/20., 0., 0.], p)
        assert reg.source == 'ground-only'
    for i in range(16, 32):
        p = SimpleNamespace(position=[i/20., 0., 0.], rotation=mount, map_lineage=1)
        reg.update(i/20., [0., 0.], [i/20., 0., 0., 0.], p)
    assert reg.source == 'stella-metric'
    p.position = [30., 0., 0.]
    goal = reg.update(32/20., [0., 0.], [1.6, 0., 0., 0.], p)
    assert reg.source == 'ground-only'
    assert goal[0] == pytest.approx(2.4)
