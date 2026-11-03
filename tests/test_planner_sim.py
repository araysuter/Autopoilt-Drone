"""Actual PyBullet motor dynamics, camera cadence, and mmap dataset contracts."""
import inspect
import json
from types import SimpleNamespace
import numpy as np
import pytest

from drone_nav.planner_sim import (IMAGE_SIZE, PLAN_INTERVAL, PlannerEnv,
                                   WaypointTracker, expert_waypoints,
                                   expert_waypoints_with_status)
from drone_nav.planner_data import PlannerDataset, collect_dataset, validate_manifest
from drone_nav.scenes import Scene, Obstacle, segment_clear


def test_expert_replans_occluded_offroute_and_boundary_recovery_states():
    # The straight original route runs below this bar. Above it, both original
    # vertices are occluded; reaching either requires first moving sideways.
    scene = Scene(41, (0., 10., -5., 5.), (1., 0.), (9., 0.),
                  (Obstacle('box', 5., 1., 3., .3, 3.),), 'yard')
    route = np.array([scene.start, scene.goal])
    env = SimpleNamespace(scene=scene, route=route,
                          raw=np.array([5., 3., 1.]), _check_ready=lambda: None)
    for position in ((5., 3., 1.), (5., 4.64, 1.), (5.05, 3.05, 1.1)):
        env.raw = np.array(position)
        assert not any(segment_clear(env.raw[:2], point, scene, .35) for point in route)
        labels, status = expert_waypoints_with_status(env)
        assert status['valid'] and status['replanned'], status
        assert status['reason'] == 'replanned_route' and status['clearance_m'] == .35
        assert labels.dtype == np.float32 and labels.shape == (3, 3)
        assert np.linalg.norm(labels[0, :2]) > .1
        previous = env.raw[:2]
        for offset in labels:
            point = env.raw[:2]+offset[:2]
            assert segment_clear(previous, point, scene, .35)
            previous = point
        np.testing.assert_array_equal(env.route, route)


def test_expert_marks_unverifiable_braking_labels_invalid():
    scene = Scene(42, (0., 10., -5., 5.), (1., 0.), (9., 0.),
                  (Obstacle('box', 5., 1., 3., .3, 3.),), 'yard')
    env = SimpleNamespace(scene=scene, route=np.array([scene.start, scene.goal]),
                          raw=np.array([5., 1.5, 1.1]), _check_ready=lambda: None)
    for position in ((5., 1.5, 1.1), (5., 4.8, 1.1)):
        env.raw = np.array(position)
        labels, status = expert_waypoints_with_status(env)
        assert not status['valid'] and status['reason'] == 'unsafe_origin'
        np.testing.assert_allclose(labels, np.tile([0., 0., -.1], (3, 1)))
    with pytest.raises(ValueError, match='clearance'):
        expert_waypoints_with_status(env, float('nan'))


def test_native_camera_cadence_and_student_telemetry():
    with PlannerEnv(family='yard', max_steps=25) as env:
        obs = env.reset(987)
        assert set(obs) == {'frame', 'state', 'timestamp', 'frame_timestamp', 'planner_due'}
        assert obs['frame'].shape == (224, 224, 3)
        assert obs['frame'].dtype == np.uint8
        assert obs['state'].shape == (13,)
        assert env.camera_renders == 1
        actual_render = env.p.getCameraImage
        dimensions = []
        def recording_camera(width, height, **kwargs):
            dimensions.append((width, height))
            return actual_render(width, height, **kwargs)
        env.p.getCameraImage = recording_camera
        try:
            tracker = WaypointTracker()
            for step in range(1, 18):
                if obs['planner_due']:
                    tracker.set_plan(expert_waypoints(env), obs['state'])
                previous_frame = obs['frame']
                obs, _, terminated, truncated, info = env.step(tracker.action(obs['state']))
                assert not terminated and not truncated
                assert obs['timestamp'] == pytest.approx(step/80)
                assert obs['frame_timestamp'] == pytest.approx((step//8)/10)
                assert obs['planner_due'] == (step % 8 == 0)
                assert env.camera_renders == 1+step//8
                if step % 8:
                    assert obs['frame'] is previous_frame
        finally:
            env.p.getCameraImage = actual_render
        assert dimensions == [(IMAGE_SIZE, IMAGE_SIZE)]*2
        assert info['simulation_time'] == pytest.approx(51/240)


@pytest.mark.parametrize('family', ['grove', 'yard', 'slalom'])
@pytest.mark.parametrize('seed', [1000, 1001])
def test_physical_waypoint_teacher_completes_collision_free(family, seed):
    with PlannerEnv(family=family, max_steps=4800) as env:
        obs, tracker = env.reset(seed), WaypointTracker()
        rng = np.random.default_rng(seed+73091)
        while True:
            if obs['planner_due']:
                labels = expert_waypoints(env)
                assert labels.shape == (3, 3)
                assert labels.dtype == np.float32
                assert np.all(np.abs(labels) <= [2., 2., .5])
                previous = env.raw[:2].copy()
                for offset in labels:
                    point = env.raw[:2]+offset[:2]
                    assert segment_clear(previous, point, env.scene, .35)
                    previous = point
                tracker.set_plan(labels, obs['state'])
            action = tracker.action(obs['state'])
            assert np.linalg.norm(action[:3]) <= .60001
            # Match demonstration perturbations: labels stay geometric while
            # applied velocity noise creates modest corrective states.
            action[:3] += rng.normal(0., .025, 3)
            obs, _, terminated, truncated, info = env.step(action)
            if terminated or truncated:
                break
        assert info['success'], (family, seed, info)
        assert not info['collision'] and not info['out_of_bounds']
        assert not info['altitude_violation']
        assert env.camera_renders == 1+info['steps']//PLAN_INTERVAL


def test_tracker_only_needs_predicted_path_and_original_state():
    assert list(inspect.signature(WaypointTracker.set_plan).parameters) == ['self', 'offsets', 'state']
    assert list(inspect.signature(WaypointTracker.action).parameters) == ['self', 'state', 'dt']
    state = np.zeros(13, dtype=np.float32)
    state[:3], state[12] = [10., 0., 0.], 1.
    tracker = WaypointTracker()
    tracker.set_plan(np.array([[.35, 0., 0.], [.7, 0., 0.], [1.2, 0., 0.]]), state)
    first = tracker.action(state)
    assert first[0] > 0 and first[1] == 0 and first[3] == 0
    # Goal-relative position anchoring retains the fixed target between plans.
    state[0] -= .1
    second = tracker.action(state)
    assert second[0] > 0
    tracker.set_plan(np.zeros((3, 3)), state)
    for _ in range(80):
        action = tracker.action(state)
    np.testing.assert_allclose(action, 0., atol=1e-7)
    with pytest.raises(ValueError):
        tracker.set_plan(np.full((3, 3), np.nan), state)


def test_mmap_episode_dataset_roundtrip_and_tamper_detection(tmp_path):
    path = collect_dataset(tmp_path/'dataset', split='validation', start_seed=500,
                           episodes=1, max_steps=17, max_seconds=1., control_noise=0.)
    manifest = validate_manifest(path, check_hashes=True)
    assert manifest['n'] == 3
    assert manifest['episodes'][0]['outcome']['success'] is False
    assert manifest['source_hashes']['planner_sim.py']
    dataset = PlannerDataset(path, split='validation')
    assert dataset.scene_ids == {'slalom:500'}
    frame, state, target = dataset[0]
    assert frame.shape == (224, 224, 3) and frame.dtype == np.uint8
    assert state.shape == (13,) and state.dtype == np.float32
    assert target.shape == (3, 3) and target.dtype == np.float32
    np.testing.assert_array_equal(dataset[-1][0], dataset[2][0])
    episode = manifest['episodes'][0]
    values = np.load(path.parent/episode['states'], mmap_mode='r+')
    values[0, 0] += 1
    values.flush()
    with pytest.raises(ValueError, match='checksum mismatch'):
        validate_manifest(path, check_hashes=True)
    manifest['episodes'].append(episode)
    path.write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match='duplicate'):
        validate_manifest(path, check_hashes=False)
