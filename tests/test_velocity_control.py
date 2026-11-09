"""Causal command frames, fast altitude feedback and simulator expert gates."""
from types import SimpleNamespace

import numpy as np
import pytest

from drone_nav.velocity_control import (CONTRACT, ACTION_SCALE, VelocityEnv, VelocityExpert,
    heading_to_world, world_to_heading, physical_velocity_action,
    normalized_velocity_action, perturb_velocity_env)


def test_action_units_and_heading_frame():
    np.testing.assert_allclose(physical_velocity_action([-1, 1, 1]), [-.55, .55, .8])
    np.testing.assert_allclose(physical_velocity_action([-3, 3, 3]), [-.55, .55, .8])
    np.testing.assert_allclose(normalized_velocity_action([-.55, .55, .8]), [-1, 1, 1])
    np.testing.assert_allclose(heading_to_world([.55, 0], np.pi/2), [0, .55], atol=1e-15)
    np.testing.assert_allclose(world_to_heading([0, .55], np.pi/2), [.55, 0], atol=1e-15)
    for invalid in ([0, 0], [0, 0, float('nan')], [0, float('inf'), 0]):
        with pytest.raises(ValueError):
            physical_velocity_action(invalid)


def test_fast_control_is_state_feedback_and_has_no_geometry_dependency():
    env = object.__new__(VelocityEnv)
    env.raw = np.zeros(20)
    env.raw[2] = 1.
    env.aviary = SimpleNamespace(M=.027, G=9.8)
    env.max_collective_n = .027*9.8/(4/9)
    hover = env._velocity_attitude(np.zeros(2), 0.)
    np.testing.assert_allclose(hover, [0, 0, 0, 4/9])
    env.raw[2], env.raw[12] = .65, -.15
    low = env._velocity_attitude(np.zeros(2), .3)
    assert low[3] > hover[3]
    assert low[2] == .3
    env.raw[10] = .5
    assert env._velocity_attitude(np.zeros(2), 0.)[1] < 0


def test_world_target_is_fixed_across_ticks_but_feedback_is_recomputed(monkeypatch):
    pytest.importorskip('pybullet')
    with VelocityEnv(max_steps=3, initial_position_jitter=0, initial_yaw_jitter=0) as env:
        env.reset(seed=1800000)
        calls = []
        original = env._velocity_attitude
        def observe(target, yaw_rate):
            calls.append((target.copy(), env.raw[10:13].copy()))
            return original(target, yaw_rate)
        monkeypatch.setattr(env, '_velocity_attitude', observe)
        obs, _, _, _, info = env.step([.5, -.2, .5])
        assert len(calls) == info['physics_ticks'] == 12
        for target, _ in calls:
            np.testing.assert_array_equal(target, calls[0][0])
        assert not np.array_equal(calls[0][1], calls[-1][1])
        assert obs['timestamp'] == obs['frame_timestamp'] == .05
        assert 'previous_action' not in obs
        assert env.settings()['contract'] == CONTRACT
        assert env.settings()['previous_action_dim'] == 0
        assert np.asarray(info['attitude_commands']).shape == (12, 4)


@pytest.mark.parametrize('kind', ['low-altitude', 'lateral-velocity', 'heading-overshoot'])
def test_zero_horizontal_control_recovers_safe_start_disturbances(kind):
    pytest.importorskip('pybullet')
    with VelocityEnv(max_steps=120, initial_position_jitter=0, initial_yaw_jitter=0) as env:
        env.reset(seed=1800000)
        ticks, yaw_target = env._ticks, env._yaw_target
        obs = perturb_velocity_env(env, kind)
        assert env._ticks == ticks and env._yaw_target == yaw_target
        assert obs['timestamp'] == obs['frame_timestamp']
        if kind == 'low-altitude':
            np.testing.assert_allclose(env.raw[[2, 12]], [.65, -.15])
        elif kind == 'lateral-velocity':
            np.testing.assert_allclose(env.raw[10:12], [0, .5])
        else:
            assert env.raw[9] == pytest.approx(.6)
        for _ in range(100):
            obs, _, term, trunc, info = env.step(np.zeros(3))
            assert not term and not trunc
            assert not info['altitude_violation'] and not info['collision']
        assert abs(env.raw[2]-1.) < .015
        assert abs(env.raw[12]) < .02
        assert np.linalg.norm(env.raw[10:12]) < .025


def test_privileged_expert_nav_proof_and_unsafe_origin_rejection():
    pytest.importorskip('pybullet')
    with VelocityEnv(max_steps=1200) as env:
        env.reset(seed=1800000)
        expert = VelocityExpert(env)
        for _ in range(1200):
            action, status = expert.action()
            assert status['valid'] and action.shape == (3,)
            _, _, term, trunc, info = env.step(action)
            if term or trunc:
                break
        assert info['success'] and not info['collision'] and not info['out_of_bounds']
        # Geometry must never become an implicit fallback command.
        expert.route = SimpleNamespace(waypoints=lambda _: (None, {'valid': False, 'reason': 'unsafe_origin'}))
        with pytest.raises(ValueError, match='unsafe_origin'):
            expert.action()
