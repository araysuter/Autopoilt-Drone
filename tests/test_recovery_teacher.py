"""Canonical recovery supervision; none of these diagnostics enter the policy."""
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

from drone_nav.recovery_teacher import (RecoveryTeacher, TEACHER_CONTRACT,
                                         _segments_clear, evaluate_teacher_takeover)
from drone_nav.scenes import Scene, Obstacle, segment_clear
from drone_nav.planner_sim import expert_waypoints_with_status


def bar_scene():
    return Scene(41, (0., 10., -5., 5.), (1., 0.), (9., 0.),
                 (Obstacle('box', 5., 1., 3., .3, 3.),), 'yard')


def assert_safe_labels(scene, position, labels):
    assert labels.dtype == np.float32 and labels.shape == (3, 3)
    assert np.isfinite(labels).all() and np.all(np.abs(labels) <= [2., 2., .5])
    previous = np.asarray(position[:2])
    for offset in labels:
        target = np.asarray(position[:2]) + offset[:2]
        assert segment_clear(previous, target, scene, .35)
        previous = target


def test_canonical_labels_ignore_stale_original_and_recovery_routes():
    scene = bar_scene()
    position = np.array([5., 3., 1.])
    old_labels = []
    for recovery in ([[5, 3], [.5, 3], [.5, 0], [9, 0]],
                     [[5, 3], [9.5, 3], [9.5, 0], [9, 0]]):
        legacy = SimpleNamespace(scene=scene, route=np.array([scene.start, scene.goal]),
                                 raw=position, _check_ready=lambda: None,
                                 _expert_recovery_scene=scene,
                                 _expert_recovery_route=np.asarray(recovery, dtype=float))
        labels, status = expert_waypoints_with_status(legacy)
        assert status['valid']
        old_labels.append(labels)
    assert old_labels[0][0, 0] < 0 < old_labels[1][0, 0]
    teacher = RecoveryTeacher(scene)
    expected, status = teacher.waypoints(position)
    # Intervening poses do not change graph state, route choice, or status.
    for other in ([2., 3., 1.], [8.8, 2., 1.], [1., 0., 1.]):
        teacher.waypoints(other)
        actual, actual_status = teacher.waypoints(position)
        np.testing.assert_array_equal(actual, expected)
        assert actual_status == status
    rebuilt, rebuilt_status = RecoveryTeacher(replace(scene)).waypoints(position)
    np.testing.assert_array_equal(rebuilt, expected)
    assert rebuilt_status == status
    assert status['valid'] and status['teacher_contract'] == TEACHER_CONTRACT
    assert_safe_labels(scene, position, expected)


@pytest.mark.parametrize('position', [[2., 3., 1.], [2.5, 4.5, 1.]])
def test_visible_old_start_does_not_force_long_backward_detour(position):
    scene = bar_scene()
    legacy = SimpleNamespace(scene=scene, route=np.array([scene.start, scene.goal]),
                             raw=np.array(position), _check_ready=lambda: None)
    old, old_status = expert_waypoints_with_status(legacy)
    assert old_status['reason'] == 'original_route' and old[0, 0] < 0
    labels, status = RecoveryTeacher(scene).waypoints(position)
    assert status['valid'] and labels[0, 0] > 0
    old_cost = np.linalg.norm(np.array(position[:2])-scene.start) + 8.
    assert status['routecost_m'] < old_cost-2.
    assert_safe_labels(scene, position, labels)


def test_vectorized_visibility_matches_exact_scalar_checks():
    scene = bar_scene()
    rng = np.random.default_rng(719)
    starts, ends = rng.uniform([-1., -6.], [11., 6.], (2, 3000, 2))
    expected = [segment_clear(a, b, scene, .35) for a, b in zip(starts, ends)]
    np.testing.assert_array_equal(_segments_clear(starts, ends, scene, .35), expected)
    points = np.array([[.35, 0.], [1.65, 1.], [5., 1.65], [5., 2.], [9., 0.]])
    np.testing.assert_array_equal(_segments_clear(points, points, scene, .35),
                                  [segment_clear(p, p, scene, .35) for p in points])


@pytest.mark.parametrize('position', [[5., 1., 1.], [5., 4.8, 1.], [np.nan, 2., 1.]])
def test_invalid_origins_have_finite_explicitly_invalid_fallback(position):
    labels, status = RecoveryTeacher(bar_scene()).waypoints(position)
    assert not status['valid'] and status['reason'] == 'unsafe_origin'
    assert status['routecost_m'] is None
    assert np.isfinite(labels).all()
    np.testing.assert_array_equal(labels[:, :2], 0.)


def test_disconnected_scene_and_at_goal_are_distinct():
    scene = bar_scene()
    blocked = replace(scene, obstacles=(Obstacle('box', 5., 0., .3, 5., 3.),))
    labels, status = RecoveryTeacher(blocked).waypoints([1., 0., 1.])
    assert not status['valid'] and status['reason'] == 'no_safe_route'
    goal_labels, goal_status = RecoveryTeacher(scene).waypoints([*scene.goal, 1.1])
    assert goal_status['valid'] and goal_status['reason'] == 'at_goal'
    assert goal_status['routecost_m'] == 0.
    np.testing.assert_allclose(goal_labels, np.tile([0., 0., -.1], (3, 1)))


def test_canonical_route_progresses_without_revisiting_in_kinematic_gate():
    scene = bar_scene()
    teacher = RecoveryTeacher(scene)
    position = np.array([2., 3., 1.])
    costs = []
    for _ in range(400):
        labels, status = teacher.waypoints(position)
        assert status['valid'], status
        costs.append(status['routecost_m'])
        if np.linalg.norm(position[:2]-scene.goal) < .1:
            break
        # Follow the first nonzero corner target; this checks route progress,
        # not PyBullet dynamics or the learned planner's tracker.
        target = next(offset for offset in labels if np.linalg.norm(offset[:2]) > 1e-5)
        position[:2] += target[:2] * min(1., .05/np.linalg.norm(target[:2]))
    assert costs[-1] < .1
    assert np.max(np.diff(costs)) < 1e-5


def test_quality_gate_stops_before_stepping_invalid_state():
    scene = bar_scene()
    env = SimpleNamespace(scene=scene, raw=np.array([5., 1., 1.]), max_steps=50, steps=0,
                          _observation=lambda: {'planner_due': True, 'state': np.zeros(13)})
    env.step = lambda _: pytest.fail('invalid label must stop the gate before action')
    result = evaluate_teacher_takeover(env)
    assert not result['success'] and not result['complete']
    assert result['stop_reason'] == 'unsafe_origin'
    with pytest.raises(ValueError, match='scene differs'):
        evaluate_teacher_takeover(env, teacher=RecoveryTeacher(replace(scene, seed=42)))


def test_physical_takeover_from_offroute_pose_and_incoming_velocity():
    from drone_nav.planner_sim import PlannerEnv
    from drone_nav.scene_suite import DIVERSE_SUITE
    with PlannerEnv(family='double_chicane', suite=DIVERSE_SUITE) as env:
        env.reset(740013)
        position = np.array([*env.scene.start, 1.]) + [.5, 1., 0.]
        assert segment_clear(position[:2], position[:2], env.scene, .35)
        ident = int(env.aviary.DRONE_IDS[0])
        env.p.resetBasePositionAndOrientation(ident, position, env.raw[3:7], physicsClientId=env.client)
        env.p.resetBaseVelocity(ident, [.2, -.1, 0.], [0., 0., 0.], physicsClientId=env.client)
        env.raw = np.asarray(env.aviary._getDroneStateVector(0), dtype=np.float64)
        result = evaluate_teacher_takeover(env)
    assert result['success'] and not result['collision'] and not result['out_of_bounds'], result
