import numpy as np
import pytest
from drone_nav.slam96_observation import SimulatedSlam, SlamConfig, CONTRACT
from drone_nav.slam_observation import SimulatedSlam as LegacySlam, SlamConfig as LegacyConfig


def clean():
    slam = SimulatedSlam(SlamConfig.zero_noise())
    slam.reset([20.,0.],seed=7)
    return slam


def sample(slam, rays=(), hits=(), velocity=(0.,0.,0.), yaw=0., dt=0.):
    return slam.update(velocity,[0.,0.,yaw],[0.,0.,0.],1.,dt,
        np.asarray(rays,dtype=float).reshape(-1,3),np.asarray(hits,dtype=bool))


def test_shape_resolution_unknown_occluded_and_old_contract():
    slam=clean()
    obs=sample(slam,[(2.,0.,0.)],[True])
    assert obs['map'].shape==(3,96,96) and obs['state'].shape==(13,)
    assert obs['map'].dtype==np.float32
    assert obs['map'][0,40,48]==1  #2 m / .25 m, no rescaling
    assert obs['map'][1,41,48]==1
    assert obs['map'][:,39,48].sum()==0  #hidden behind the measured obstacle
    assert obs['map'][:,0,0].sum()==0
    assert slam._grid.shape==(3,256,256)
    assert slam.metadata()['observation_contract']==CONTRACT
    legacy=LegacySlam(LegacyConfig.zero_noise())
    assert legacy.reset([20.,0.],seed=7)['map'].shape==(3,32,32)
    with pytest.raises(ValueError): SlamConfig(ego_size=32)
    with pytest.raises(ValueError): SlamConfig(resolution=.5)
    with pytest.raises(ValueError): LegacyConfig(ego_size=96)
    with pytest.raises(TypeError): SimulatedSlam(LegacyConfig())


def test_memory_beyond_old_crop_and_current_sensor_range_rotates_and_moves():
    slam=clean()
    sample(slam,[(7.,0.,0.)],[True])
    #Travel backwards4 m, so a previously observed hit is now11 m ahead.
    for _ in range(4): obs=sample(slam,velocity=(-1.,0.,0.),dt=1.)
    assert obs['map'][0,4,48]==1
    assert obs['map'][:,3,48].sum()==0
    turned=sample(slam,yaw=np.pi/2)
    assert turned['map'][0,48,92]==1
    assert turned['map'][2,48,48]==1


def test_outside_persistent_grid_is_unknown_without_wrapping():
    slam=clean()
    for _ in range(31): obs=sample(slam,velocity=(1.,0.,0.),dt=1.)
    assert obs['map'][:,:44].sum()==0
    assert obs['map'][2,48,48]==1
