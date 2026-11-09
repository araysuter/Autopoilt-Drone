import numpy as np
from types import SimpleNamespace
from drone_nav.slam96_env import SlamEnv, depth_rays
from drone_nav.slam_env import depth_rays as legacy_depth_rays
from drone_nav.slam96_observation import SimulatedSlam, SlamConfig


def test_same_camera_depth_range_and_projection():
    assert depth_rays is legacy_depth_rays
    rays,hits=depth_rays(np.ones((224,224)),np.eye(3),0.)
    assert not hits.any()
    assert np.linalg.norm(rays-[.06,0.,.025],axis=1).max()<=8.+1e-12
    z=(25.-.03*25./2.)/(25.-.03)
    rays,hits=depth_rays(np.full((224,224),z),np.eye(3),0.)
    np.testing.assert_allclose(rays[:,0],2.06,atol=1e-6)
    assert hits.all() and rays[:,1].min()<0<rays[:,1].max()


def test_student_refresh_map96_does_not_read_world_xy_or_live_goal():
    env=object.__new__(SlamEnv)
    env._slam_ready=True;env.slam=SimulatedSlam(SlamConfig.zero_noise());env.slam.reset([20.,0.],3)
    env.raw=np.zeros(20);env.raw[2]=1.;env.raw[6]=1.
    env.p=SimpleNamespace(getMatrixFromQuaternion=lambda q:np.eye(3).reshape(-1))
    env._ticks=0;env.dt=1/240;env._slam_time=0.;env._slam_render=-1;env.camera_renders=1
    env._rays=np.array([[2.,0.,0.]]);env._hits=np.array([True]);env._frame=np.zeros((224,224,3),np.uint8)
    env._frame_timestamp=0.;env.steps=0
    a=env._observation()
    assert a['map'].shape==(3,96,96)
    env.raw[:2]=[1000.,-3000.];env.goal=np.array([-100.,400.,1.]);env.camera_renders+=1
    b=env._observation()
    np.testing.assert_array_equal(a['state'],b['state'])
    np.testing.assert_array_equal(a['map'],b['map'])
