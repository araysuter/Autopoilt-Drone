"""Causal command frames, fast altitude feedback and simulator expert gates."""
from types import SimpleNamespace

import numpy as np
import pytest

from drone_nav.velocity_control import (CONTRACT, ACTION_SCALE, VelocityEnv, VelocityExpert,
    heading_to_world, world_to_heading, physical_velocity_action,
    normalized_velocity_action, perturb_velocity_env)
from drone_nav.velocity_control import segment_aabb_clearance, VELOCITY_TEACHER
from drone_nav.scenes import Obstacle, Scene, segment_clear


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


def test_corner_escape_preserves_physical_clearance_and_rejects_real_unsafe_origins():
    obstacle = Obstacle('box', 2., 2., .3, .3, 3.)
    scene = Scene(1, (-3., 7., -3., 7.), (0., 0.), (6., 0.), (obstacle,))
    origin = np.array([1.35, 1.35])
    # Conservative square inflation rejects this diagonally clear point.
    assert not segment_clear(origin, origin, scene, .4)
    assert segment_aabb_clearance(origin, origin, obstacle) == pytest.approx(np.sqrt(2)*.35)
    assert segment_aabb_clearance([0., 2.], [4., 2.], obstacle) == 0
    assert segment_aabb_clearance([0., 1.], [4., 1.], obstacle) == pytest.approx(.7)
    assert segment_aabb_clearance([1., 1.5], [1.5, 1.], obstacle) == pytest.approx(np.sqrt(2)*.45)
    # Both endpoints can be clear while the intervening segment is unsafe.
    assert segment_aabb_clearance([1., 1.6], [3., 1.6], obstacle) == pytest.approx(.1)
    env = SimpleNamespace(scene=scene, raw=np.zeros(20))
    env.raw[:3] = [*origin, 1.]
    expert = VelocityExpert(env)
    target, status = expert._corner_escape({'reason': 'unsafe_origin'})
    assert status['reason'] == 'euclidean_corner_escape'
    assert segment_clear(target, target, scene, .4)
    assert segment_aabb_clearance(origin, target, obstacle) >= .4
    env.raw[:2] = [1.5, 1.5]  # Actual Euclidean clearance is only 0.283 m.
    with pytest.raises(ValueError, match='unsafe_origin'):
        expert.action()


def test_actual_validation_drift_corner_recovers_without_reducing_margin(monkeypatch):
    pytest.importorskip('pybullet')
    with VelocityEnv(max_steps=1200) as env:
        env.reset(seed=1710001, family='staggered_poles')
        expert, escape_steps, clearances = VelocityExpert(env), [], []
        original = env._velocity_attitude
        def measure(target, yaw_rate):
            clearances.append(min(segment_aabb_clearance(env.raw[:2], env.raw[:2], o)
                                  for o in env.scene.obstacles))
            return original(target, yaw_rate)
        monkeypatch.setattr(env, '_velocity_attitude', measure)
        for step in range(1200):
            if step == 40:
                perturb_velocity_env(env, 'drift')
            action, status = expert.action()
            assert status['velocity_teacher_contract'] == VELOCITY_TEACHER
            if status['reason'] == 'euclidean_corner_escape':
                escape_steps.append(step)
            _, _, term, trunc, info = env.step(action)
            if term or trunc:
                break
        assert escape_steps and escape_steps[0] == 47
        assert min(clearances) >= .4
        assert info['success'] and not info['collision'] and not info['out_of_bounds']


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


class DisturbancePhysics:
    """Minimal pose/velocity engine for checking exact registered mutations."""
    def __init__(self, env, contact_at_low_altitude=False, origin_contact=False):
        self.env=env
        self.contact_at_low_altitude=contact_at_low_altitude
        self.origin_contact=origin_contact
    def performCollisionDetection(self, **kwargs): pass
    def getContactPoints(self, **kwargs):
        return [(1,)] if self.origin_contact or (self.contact_at_low_altitude and self.env.raw[2]<.8) else []
    def getQuaternionFromEuler(self, angles): return [*angles,1.]
    def resetBasePositionAndOrientation(self, body, pos, quat, **kwargs):
        self.env.raw[:3]=pos
        self.env.raw[3:7]=quat
        self.env.raw[7:10]=quat[:3]
    def resetBaseVelocity(self, body, linearVelocity, angularVelocity, **kwargs):
        self.env.raw[10:13]=linearVelocity
        self.env.raw[13:16]=angularVelocity


def disturbance_fixture(**physics):
    env=SimpleNamespace(raw=np.zeros(20),client=3,_ticks=480,_yaw_target=.9,scene=None)
    env.raw[:3]=[1.35,1.35,1.]
    env.raw[6]=1.
    env.raw[10:13]=[.1,-.1,.02]
    env.integral_attitude=np.array([.1,.2,.3])
    env.p=DisturbancePhysics(env,**physics)
    env.aviary=SimpleNamespace(DRONE_IDS=[7],_updateAndStoreKinematicInformation=lambda:None,
        _getDroneStateVector=lambda _:env.raw.copy())
    env._check_ready=lambda:None
    env._camera=lambda:None
    env._observation=lambda:{'timestamp':env._ticks/240.,'state':env.raw.copy()}
    return env


@pytest.mark.parametrize('kind', ['low-altitude','lateral-velocity','heading-overshoot'])
def test_physical_evaluation_disturbances_do_not_query_teacher_or_move_xy(kind,monkeypatch):
    from drone_nav import velocity_control as control
    env=disturbance_fixture()
    before=env.raw.copy()
    def forbidden(*args,**kwargs): raise AssertionError('Physical evaluation queried privileged teacher')
    monkeypatch.setattr(control,'RecoveryTeacher',forbidden)
    obs=perturb_velocity_env(env,kind,semantics=control.EVALUATION_DISTURBANCE_CONTRACT)
    np.testing.assert_array_equal(env.raw[:2],before[:2])
    assert env._ticks==480 and env._yaw_target==.9 and obs['timestamp']==2.
    np.testing.assert_array_equal(env.integral_attitude,[.1,.2,.3])
    if kind=='low-altitude':
        np.testing.assert_array_equal(env.raw[[2,12]],[.65,-.15])
        np.testing.assert_array_equal(env.raw[10:12],before[10:12])
    elif kind=='lateral-velocity':
        np.testing.assert_allclose(env.raw[10:12],before[10:12]+[0.,.5])
        np.testing.assert_array_equal(env.raw[:3],before[:3])
    else:
        assert env.raw[9]==pytest.approx(.6)
        np.testing.assert_array_equal(env.raw[:3],before[:3])
        np.testing.assert_array_equal(env.raw[10:13],before[10:13])


def test_evaluation_physical_contact_checks_reject_and_restore_exact_origin():
    from drone_nav.velocity_control import EVALUATION_DISTURBANCE_CONTRACT
    env=disturbance_fixture(contact_at_low_altitude=True)
    before=env.raw.copy()
    with pytest.raises(ValueError,match='candidate physically collides'):
        perturb_velocity_env(env,'low-altitude',semantics=EVALUATION_DISTURBANCE_CONTRACT)
    np.testing.assert_array_equal(env.raw,before)
    env=disturbance_fixture(origin_contact=True)
    before=env.raw.copy()
    with pytest.raises(ValueError,match='origin physically collides'):
        perturb_velocity_env(env,'heading-overshoot',semantics=EVALUATION_DISTURBANCE_CONTRACT)
    np.testing.assert_array_equal(env.raw,before)


def test_default_training_disturbance_keeps_legacy_route_rejection(monkeypatch):
    from drone_nav import velocity_control as control
    env=disturbance_fixture()
    before=env.raw.copy()
    monkeypatch.setattr(control,'RecoveryTeacher',lambda *args,**kwargs:SimpleNamespace(
        waypoints=lambda _: (None,{'valid':False,'reason':'unsafe_origin'})))
    with pytest.raises(ValueError,match='unsafe_origin'):
        perturb_velocity_env(env,'drift')
    np.testing.assert_array_equal(env.raw,before)
    with pytest.raises(ValueError,match='Unknown disturbance semantics'):
        perturb_velocity_env(env,'drift',semantics='unregistered')
