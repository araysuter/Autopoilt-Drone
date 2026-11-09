import unittest
import numpy as np
from drone_nav.slam_env import depth_rays

class DepthRaysTests(unittest.TestCase):
    def test_depth_to_heading_and_range(self):
        # OpenGL z buffer for a planar wall at forward distance 2m.
        z=(25.-.03*25./2.)/(25.-.03)
        rays,hits=depth_rays(np.full((224,224),z),np.eye(3),0.)
        self.assertGreater(len(rays),0)
        self.assertTrue(hits.all())
        np.testing.assert_allclose(rays[:,0],2.06,atol=1e-6)
        self.assertTrue(np.any(rays[:,1]>0) and np.any(rays[:,1]<0))
    def test_no_hit_sky_is_range_limited(self):
        rays,hits=depth_rays(np.ones((224,224)),np.eye(3),0.)
        self.assertFalse(hits.any())
        self.assertLess(np.linalg.norm(rays,axis=1).max(),8.1)
    def test_heading_rotation_invariance(self):
        angle=.7;c,s=np.cos(angle),np.sin(angle)
        rot=np.array([[c,-s,0],[s,c,0],[0,0,1]])
        a,_=depth_rays(np.full((224,224),.98),np.eye(3),0)
        b,_=depth_rays(np.full((224,224),.98),rot,angle)
        np.testing.assert_allclose(a,b,atol=1e-12)
if __name__=='__main__':unittest.main()

def test_student_refresh_does_not_read_world_xy_or_live_goal():
    from drone_nav.slam_env import SlamEnv
    from drone_nav.slam_observation import SimulatedSlam,SlamConfig
    from types import SimpleNamespace
    env=object.__new__(SlamEnv)
    env._slam_ready=True;env.slam=SimulatedSlam(SlamConfig.zero_noise());env.slam.reset([10.,0.],3)
    env.raw=np.zeros(20);env.raw[2]=1.;env.raw[6]=1.
    env.p=SimpleNamespace(getMatrixFromQuaternion=lambda q:np.eye(3).reshape(-1))
    env._ticks=0;env.dt=1/240;env._slam_time=0.;env._slam_render=-1;env.camera_renders=1
    env._rays=np.array([[2.,0.,0.]]);env._hits=np.array([True]);env._frame=np.zeros((224,224,3),np.uint8)
    env._frame_timestamp=0.;env.steps=0
    a=env._observation()
    env.raw[:2]=[1000.,-3000.];env.goal=np.array([-100.,400.,1.]);env.camera_renders+=1
    b=env._observation()
    np.testing.assert_array_equal(a['state'],b['state']);np.testing.assert_array_equal(a['map'],b['map'])
