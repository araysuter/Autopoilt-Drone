import inspect
import numpy as np
import pytest
from drone_nav.slam_observation import SimulatedSlam,SlamConfig,CONTRACT

EMPTY=np.empty((0,3))
HITS=np.empty(0,dtype=np.bool_)


def sample(slam, *, velocity=(0.,0.,0.), yaw=0., altitude=1., dt=.05, rays=EMPTY, hits=HITS):
    return slam.update(velocity,[0.,0.,yaw],[0.,0.,0.],altitude,dt,rays,hits)


def clean(goal=(5.,0.),**kwargs):
    slam=SimulatedSlam(SlamConfig.zero_noise())
    slam.reset(goal,seed=7,**kwargs)
    return slam


def test_estimated_local_goal13_contract_and_no_true_pose_sensor_inputs():
    slam=clean()
    result=sample(slam,velocity=(1.,0.,0.),dt=1.)
    np.testing.assert_allclose(result['state'][:6],[4.,0.,0.,1.,0.,0.],atol=1e-6)
    assert result['state'].shape==(13,) and result['state'].dtype==np.float32
    assert result['map'].shape==(3,32,32) and result['map'].dtype==np.float32
    assert 'position' not in inspect.signature(slam.update).parameters
    assert 'goal' not in inspect.signature(slam.update).parameters
    assert slam.metadata()['observation_contract']==CONTRACT
    assert slam.metadata()['map_channels']==['occupied','observed_free','visited']
    result['state'][:]=999;result['map'][:]=999
    assert not np.any(slam.observation()['map']==999)
    assert not np.any(slam.observation()['state']==999)


def test_launch_heading_anchor_goal_rotation_and_altitude_are_estimated():
    slam=clean(initial_yaw=1.2)
    result=sample(slam,yaw=1.2,dt=0.,altitude=.8)
    np.testing.assert_allclose(result['state'][:3],[5.,0.,.2],atol=1e-6)
    result=sample(slam,yaw=1.2+np.pi/2,dt=0.,altitude=.8)
    np.testing.assert_allclose(result['state'][:3],[0.,-5.,.2],atol=1e-6)
    assert result['state'][8]==pytest.approx(np.pi/2)
    assert result['state'][12]==pytest.approx(.8)
    # Forward movement after a quarter turn is launch-local +y.
    result=sample(slam,velocity=(1.,0.,0.),yaw=1.2+np.pi/2,dt=1.)
    np.testing.assert_allclose(result['state'][:2],[-1.,-5.],atol=1e-6)


def test_only_measured_visible_rays_mark_occupancy_and_clear_no_occluded_cells():
    slam=clean()
    result=sample(slam,dt=0.,rays=np.array([[1.,0.,0.]]),hits=np.array([True]))
    occupancy,free,visited=result['map']
    assert occupancy[12,16]==1 and free[12,16]==0
    assert free[13,16]==1 and free[14,16]==1 and free[15,16]==1
    assert occupancy[8,16]==free[8,16]==visited[8,16]==0  # behind measured hit
    assert occupancy[16,8]==free[16,8]==visited[16,8]==0 # unseen side
    assert visited[16,16]==1
    # A measured no-hit range endpoint is free, never occupied.
    other=clean()
    result=sample(other,dt=0.,rays=np.array([[1.,0.,0.]]),hits=np.array([False]))
    assert result['map'][1,12,16]==1 and result['map'][0].sum()==0


def test_map_is_persistent_launch_local_then_rasterized_in_current_heading():
    slam=clean()
    sample(slam,dt=0.,rays=np.array([[1.,0.,0.]]),hits=np.array([True]))
    turned=sample(slam,yaw=np.pi/2,dt=0.)
    # Previously-forward obstacle is now on the right: column increases.
    assert turned['map'][0,16,20]==1
    assert turned['map'][0,12,16]==0
    moved=sample(slam,velocity=(1.,0.,0.),yaw=np.pi/2,dt=.5)
    assert moved['map'][2,16,16]==1
    assert moved['map'][2,18,16]==1


def test_horizontal_slice_filters_floor_and_clips_out_of_band_rays():
    slam=clean()
    # Floor ray has a steep vertical slope and contributes nothing.
    result=sample(slam,dt=0.,rays=np.array([[1.,0.,-.8]]),hits=np.array([True]))
    assert result['map'][:2].sum()==0
    # Near-horizontal ray leaves the +/- .35 m band at horizontal distance 5 m.
    sample(slam,dt=0.,rays=np.array([[10.,0.,.7]]),hits=np.array([True]))
    assert slam.observation()['map'][0].sum()==0
    assert slam.observation()['map'][1,4,16]==1
    # It must not clear indefinitely to the distant supplied endpoint.
    moved=sample(slam,velocity=(3.,0.,0.),dt=1.)
    assert moved['map'][1,0,16]==0


def test_seeded_nonzero_default_drift_and_zero_noise_opt_out():
    a,b,c=SimulatedSlam(),SimulatedSlam(),clean()
    a.reset((5.,0.),seed=11);b.reset((5.,0.),seed=11)
    for _ in range(80):
        first=sample(a,velocity=(.2,0.,0.));second=sample(b,velocity=(.2,0.,0.))
        exact=sample(c,velocity=(.2,0.,0.))
        np.testing.assert_array_equal(first['state'],second['state'])
    assert not np.allclose(first['state'],exact['state'],atol=1e-4)
    np.testing.assert_allclose(exact['state'][:2],[4.2,0.],atol=1e-5)
    assert a.metadata()['noise']['velocity_bias_std']>0


def test_dt0_sensor_refresh_is_idempotent_but_disturbances_are_visible():
    slam=SimulatedSlam();slam.reset((5.,0.),seed=42)
    first=sample(slam,dt=0.)
    repeated=sample(slam,dt=0.)
    np.testing.assert_array_equal(first['state'],repeated['state'])
    np.testing.assert_array_equal(first['map'],repeated['map'])
    disturbed=sample(slam,dt=0.,yaw=.6,velocity=(0.,.5,0.),altitude=.65)
    assert disturbed['state'][8]==pytest.approx(.6)
    assert disturbed['state'][4]-first['state'][4]==pytest.approx(.5)
    assert disturbed['state'][12]-first['state'][12]==pytest.approx(-.35)
    # No time passed, so only orientation changes the goal representation.
    np.testing.assert_allclose(disturbed['state'][:2],_goal_rotated(.6),atol=1e-5)


def _goal_rotated(yaw): return [5*np.cos(yaw),-5*np.sin(yaw)]


def test_causal_prefix_independent_of_future_sensor_history():
    a,b=clean(),clean()
    for _ in range(5):
        one=sample(a,velocity=(.4,0.,0.));two=sample(b,velocity=(.4,0.,0.))
    prefix_state=one['state'].copy();prefix_map=one['map'].copy()
    sample(a,velocity=(-.5,0.,0.),rays=np.array([[1.,0.,0.]]),hits=np.array([True]))
    sample(b,yaw=1.,velocity=(.9,.8,0.))
    np.testing.assert_array_equal(prefix_state,two['state'])
    np.testing.assert_array_equal(prefix_map,two['map'])


def test_rejects_malformed_sensor_inputs_and_requires_reset():
    slam=SimulatedSlam()
    with pytest.raises(RuntimeError): sample(slam)
    slam.reset((1.,0.),seed=1)
    for values in ({'velocity':(np.nan,0.,0.)},{'dt':-1.},{'dt':1.1},
                   {'rays':np.zeros((1,3)),'hits':np.array([1])},
                   {'rays':np.zeros((1,2)),'hits':np.array([True])}):
        with pytest.raises(ValueError): sample(slam,**values)
