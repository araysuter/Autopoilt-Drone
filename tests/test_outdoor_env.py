"""Bounded real-physics teacher checks; no neural training or downloads."""
import numpy as np
import pytest
from drone_nav.outdoor_env import OutdoorDroneEnv


@pytest.mark.parametrize('family', ['grove','yard','slalom'])
def test_physical_teacher_two_held_out_seeds(family):
    with OutdoorDroneEnv(family=family,max_steps=1200) as env:
        for seed in (1000,1001):
            obs=env.reset(seed)
            assert obs['frames'].shape==(4,96,96,3)
            assert obs['frames'].dtype==np.uint8
            assert obs['state'].shape==(13,)
            assert len(env.obstacle_ids)>=len(env.scene.obstacles)
            while True:
                action=env.teacher_action()
                obs,_,term,trunc,info=env.step(action)
                if term or trunc: break
            assert info['success'], (family,seed,info)
            assert not info['collision'] and not info['out_of_bounds']
            assert not info['altitude_violation']


def test_teacher_stops_when_learner_state_has_no_visible_route():
    from drone_nav.scenes import segment_clear
    with OutdoorDroneEnv(family='yard',max_steps=30) as env:
        env.reset(0)
        position=[2.972613679,1.244421852,1.]
        drone=int(env.aviary.DRONE_IDS[0])
        env.p.resetBasePositionAndOrientation(drone,position,[0.,0.,0.,1.],
                                             physicsClientId=env.client)
        env.p.resetBaseVelocity(drone,[0.,0.,0.],[0.,0.,0.],physicsClientId=env.client)
        env.aviary._updateAndStoreKinematicInformation()
        env.raw=np.asarray(env.aviary._getDroneStateVector(0),dtype=np.float64)
        assert not any(segment_clear(env.raw[:2],point,env.scene,.3) for point in env.route)
        assert not env.p.getContactPoints(bodyA=drone,physicsClientId=env.client)
        action=env.teacher_action()
        np.testing.assert_array_equal(action,np.zeros(4,dtype=np.float32))
        # The finite stationary check establishes this state's stopping behavior;
        # it does not claim a stop can avoid collision with arbitrary momentum.
        for _ in range(20):
            _,_,terminated,truncated,info=env.step(env.teacher_action())
            assert not info['collision'] and not info['out_of_bounds']
            assert not terminated and not truncated
