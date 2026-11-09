from types import SimpleNamespace
import numpy as np
import pytest
from drone_nav.recovery96_env import (RecoveryEnv,RecoveryExpert,RecoverySlam,sensor_config,
    recovery_scenario,clearance_xy,GOAL_HOLD_STEPS)
from drone_nav.slam96_observation import SlamConfig
from drone_nav.velocity_control import physical_velocity_action


def test_sensor_profiles_are_explicit_without_mutating_original():
    nominal=sensor_config('low-drift');stress=sensor_config('legacy-stress')
    assert nominal.velocity_bias_std==.0002 and nominal.velocity_noise_std==.003
    assert nominal.yaw_rate_bias_std==.00006 and nominal.yaw_increment_noise_std==.0002
    assert nominal.altitude_noise_std==SlamConfig().altitude_noise_std
    assert stress==SlamConfig() and nominal.ego_size==96 and nominal.resolution==.25
    assert RecoverySlam().metadata()['observation_contract']!=RecoverySlam('legacy-stress').metadata()['observation_contract']
    with pytest.raises(ValueError): sensor_config('unknown')


def test_capture_requires_stationary_twenty_consecutive_safe_steps():
    env=object.__new__(RecoveryEnv);env.raw=np.zeros(20);env._goal_hold_steps=0
    env.raw[10]=.4
    assert env._goal_capture(.1,False,False)[0] is False
    assert env._goal_hold_steps==0
    env.raw[10]=.079
    for _ in range(GOAL_HOLD_STEPS-1): assert env._goal_capture(.1,False,False)[0] is False
    assert env._goal_capture(.1,False,False)[0] is True
    for values in ((.23,False,False),(.1,True,False),(.1,False,True)):
        assert not env._goal_capture(*values)[0] and env._goal_hold_steps==0
    env.raw[10]=.08
    assert not env._goal_capture(.1,False,False)[0]


def make_scene():
    return SimpleNamespace(bounds=(-5.,25.,-5.,5.),obstacles=[],goal=(18.,0.))


def make_env():
    raw=np.zeros(20);raw[2]=1.;raw[6]=1.
    return SimpleNamespace(raw=raw,goal=np.array([18.,0.,1.]),
        scene=make_scene(),route=np.array([[0.,0.],[9.,0.],[18.,0.]]))


def test_scenarios_deterministic_safe_and_reverse_goal_inputs():
    env=make_env()
    for kind in ('near-goal-overshoot','cross-track-late-correction','dagger'):
        case=recovery_scenario(env,kind)
        assert case==recovery_scenario(env,kind)
        point=np.array(case['position_world_xyz'])
        assert clearance_xy(env.scene,point[:2])>=.45
        assert np.linalg.norm(case['velocity_world_xyz'])<=1.5
        if kind=='dagger':
            assert 3.<=np.linalg.norm(point[:2]-env.goal[:2])<=5.
            from drone_nav.recovery_teacher import RecoveryTeacher
            _,status=RecoveryTeacher(env.scene,clearance=.4).waypoints(point)
            assert status['valid'] and 3.<=status['routecost_m']<=5.
    case=recovery_scenario(env,'near-goal-overshoot')
    delta=env.goal[:2]-np.array(case['position_world_xyz'])[:2]
    facing=np.array([np.cos(case['yaw']),np.sin(case['yaw'])])
    assert delta@facing<0 #goal behind camera, expert must supply reverse labels
    assert delta@np.array(case['velocity_world_xyz'])[:2]<0 #momentum is away from target
    assert case['position_world_xyz'][0]>env.goal[0] #actual post-goal pose on open approach
    assert clearance_xy(env.scene,np.array(case['position_world_xyz'])[:2])>=.65
    assert recovery_scenario(env,'baseline') is None
    with pytest.raises(ValueError): recovery_scenario(env,'unknown')


def test_teacher_brakes_reverses_and_holds_without_route_lookup():
    env=make_env();env.raw[:2]=[17.9,0.];env.raw[10]=.5
    expert=object.__new__(RecoveryExpert);expert.env=env
    action,status=expert.action()
    physical=physical_velocity_action(action)
    assert physical[0]<0 and status['reason']=='damped-goal-capture'
    env.raw[:2]=[17.95,0.];env.raw[10]=.01
    action,status=expert.action()
    np.testing.assert_array_equal(action,np.zeros(3))
    assert status['reason']=='zero-hold'
    env.raw[:2]=[17.5,0.];env.raw[9]=np.pi;env.raw[10]=0.
    action,status=expert.action()
    assert action[0]<0


def test_step_does_not_inherit_legacy_early_success_stop():
    env=object.__new__(RecoveryEnv)
    env.raw=np.zeros(20);env.raw[2]=1.;env.raw[6]=1.
    env.goal=np.array([.1,0.,1.]);env.scene=make_scene()
    env._goal_hold_steps=0;env._ticks=0;env.steps=0;env.max_steps=100
    env.substeps=12;env.dt=1/240;env._yaw_target=0.;env.client=0
    env._check_ready=lambda:None
    env._velocity_attitude=lambda velocity,yaw:np.zeros(4)
    env._attitude_rpm=lambda attitude:(np.zeros(4),False)
    env._camera=lambda:None;env._observation=lambda:{'state':np.zeros(13)}
    env.p=SimpleNamespace(getContactPoints=lambda **kwargs:[])
    env.aviary=SimpleNamespace(DRONE_IDS=[1],step=lambda rpm:(np.array([env.raw.copy()]),None,None,None,None))
    for index in range(20):
        _,_,done,truncated,info=env.step(np.zeros(3))
        assert done==(index==19) and not truncated
        assert info['goal_hold_steps']==index+1
    assert info['success'] and info['horizontal_speed']==0.


def test_dagger_rejects_physically_near_goal_route_and_searches_earlier_segments():
    env=make_env()
    # Route indices are not a safe distance proxy: its final segment is tiny.
    env.route=np.array([[0.,0.],[17.8,0.],[18.,0.]])
    case=recovery_scenario(env,'dagger')
    assert np.linalg.norm(np.array(case['position_world_xyz'])[:2]-env.goal[:2])>=3.
    env.route=np.array([[17.8,0.],[18.,0.]])
    with pytest.raises(ValueError,match='No safe DAgger launch'):
        recovery_scenario(env,'dagger')


def test_dagger_caps_canonical_remaining_route_and_densifies_launch_search():
    from drone_nav.recovery_teacher import RecoveryTeacher
    env=make_env()
    env.route=np.array([[0.,0.],[18.,0.]])
    case=recovery_scenario(env,'dagger')
    point=np.asarray(case['position_world_xyz'])
    _,status=RecoveryTeacher(env.scene,clearance=.4).waypoints(point)
    assert 3.<=status['routecost_m']<=5.
    assert clearance_xy(env.scene,point[:2])>=.8
    # Quarter/mid/three-quarter samples on this long segment miss3..5m.
    assert not any(3.<=abs(18.-fraction*18.)<=4. for fraction in (.25,.5,.75))


def test_dagger_refuses_safe_but_overlong_teacher_route(monkeypatch):
    import drone_nav.recovery96_env as recovery_module
    class OverlongTeacher:
        def __init__(self,scene,clearance): pass
        def waypoints(self,position):
            return np.zeros((1,3)),{'valid':True,'routecost_m':13.8}
    monkeypatch.setattr(recovery_module,'RecoveryTeacher',OverlongTeacher)
    with pytest.raises(ValueError,match='No safe DAgger launch'):
        recovery_scenario(make_env(),'dagger')
