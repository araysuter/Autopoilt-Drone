from types import SimpleNamespace as NS

import cv2
import numpy as np

from experiments.reward100k.camera_depth_fusion import CameraProfile, DepthResult
from experiments.reward100k.camera_map_prior import CameraMapPrior, RecentCells, free_ranges, metric_scale
from experiments.reward100k.range_control import HALF


def inputs(size=128):
    profile = CameraProfile.simulator_90deg(size=size, pitch_deg=0.)
    rgb = np.random.default_rng(12).integers(0, 256, size=(size, size, 3), dtype=np.uint8)
    depth = DepthResult(np.full((size, size), 2., np.float32), np.ones((size,size)), np.ones((size,size), bool), 0)
    uv = np.array([(x,y) for x in range(-3,4) for y in range(-3,4)], dtype=float) * .08
    points = np.column_stack([uv, np.ones(len(uv))])
    tracked = NS(status='tracked', tracked_camera_points=points, rotation=np.eye(3),
                 position=np.zeros(3), map_lineage=0)
    return profile, rgb, depth, tracked


def test_scale_uses_same_exposure_landmark_depth_and_rejects_missing_data():
    profile, _, depth, tracked = inputs()
    assert metric_scale(tracked, depth, profile) == 2.
    assert metric_scale(NS(status='lost', tracked_camera_points=None), depth, profile) is None
    depth.observed.fill(False)
    assert metric_scale(tracked, depth, profile) is None


def test_launch_motion_fuses_nonzero_stella_origin_and_image_correspondences():
    profile, rgb, depth, tracked = inputs()
    goal = np.array([10., 0., 0.])
    prior = CameraMapPrior(profile, goal)
    tracked.position[:] = [50., -20., 100.]
    prior.update(rgb, tracked, depth, 0.)
    assert prior.valid and not prior.residual_allowed
    # A 2-pixel left image shift when looking at a frontoparallel plane 2 m away
    # corresponds to +.0625 m camera-right or -.0625 m in the body's left axis.
    image = cv2.warpAffine(rgb, np.float32([[1, 0, -2], [0, 1, 0]]), (128,128))
    now = NS(**{**vars(tracked), 'position': tracked.position + [.03125, 0., 0.]})
    prior.update(image, now, depth, .2)
    assert prior.status == 'depth-and-stella'
    assert abs(prior.last_body[1] + .0625) < .01
    assert abs(prior.heading_goal[1] - .0625) < .01
    state = prior.policy_state(np.full(13, 12345.), .2)
    assert state.shape == (19,) and np.allclose(state[:3], prior.heading_goal)
    assert state[3] == 12345 and 0 < state[8] < .4


def test_fresh_lineage_is_not_joined_at_an_unknown_pose_and_stale_command_clears():
    profile, rgb, depth, tracked = inputs()
    prior = CameraMapPrior(profile, [8, 0, 0])
    blank = np.zeros_like(rgb)
    prior.update(blank, tracked, depth, 0.)
    new = NS(**{**vars(tracked),'map_lineage':1,'position':np.ones(3)*50.})
    assert not prior.update(blank, new, depth, .2).any()
    assert prior.status == 'unlocalized' and not prior.valid and not prior.residual_allowed
    assert np.all(prior.policy_state(np.ones(13), .2)[:3] == 0.)
    prior = CameraMapPrior(profile, [8, 0, 0])
    assert prior.update(rgb, tracked, depth, 0.)[2] > 0.
    assert not prior.policy_state(np.ones(13), .5)[:3].any() and not prior.command.any()


def test_observed_and_unknown_cells_expire_and_low_agreement_never_clears():
    profile, _, depth, _ = inputs()
    scan = np.full(360, np.nan)
    free = free_ranges(depth, profile, np.eye(3))
    assert 1.8 < free[0] < 2. and np.isnan(free[180])
    scan[0] = 1.
    mem = RecentCells()
    origin = np.zeros(2)
    known, occupied = mem.update(scan, free, origin, 0., 0.)
    assert occupied[HALF+5,HALF] and known[HALF+2,HALF] and not known[HALF-2,HALF]
    depth.confidence.fill(.1)
    weak = free_ranges(depth, profile, np.eye(3))
    assert not np.isfinite(weak).any()
    known, occupied = mem.update(np.full(360,np.nan), weak, origin, 0., 18.1)
    assert not known.any() and not occupied.any()
