"""Diverse suite geometry and full physical expert flights, without training."""
from dataclasses import asdict
import hashlib
import json
import numpy as np
import pytest

from drone_nav.scene_suite import (DIVERSE_FAMILIES, DIVERSE_SUITE, LEGACY_SUITE,
    generate_suite_scene, scene_appearance, scene_families, scene_family)
from drone_nav.scenes import generate_scene, plan_route, segment_clear
from drone_nav.planner_sim import (PLANNER_SETTINGS, PlannerEnv, WaypointTracker,
                                   expert_waypoints, planner_settings)


def test_suite_metadata_keeps_legacy_and_tensor_contracts():
    assert planner_settings() == PLANNER_SETTINGS
    assert 'scene_suite' not in planner_settings()
    diverse = planner_settings(DIVERSE_SUITE)
    assert diverse['scene_suite'] == diverse['scene_version'] == DIVERSE_SUITE
    assert diverse['scene_families'] == list(DIVERSE_FAMILIES)
    for key in ('contract', 'image_size', 'physics_hz', 'tracker_hz', 'planner_hz',
                'physics_substeps', 'waypoint_limits_m'):
        assert diverse[key] == PLANNER_SETTINGS[key]
    assert len(set(DIVERSE_FAMILIES)) == 20
    assert scene_families() == ('grove', 'yard', 'slalom')
    for index, family in enumerate(DIVERSE_FAMILIES):
        assert scene_family(DIVERSE_SUITE, 'mixed', 1000+index) == family
    with pytest.raises(ValueError):
        scene_families('unknown')
    with pytest.raises(ValueError):
        scene_family(DIVERSE_SUITE, 'yard', 0)
    assert generate_suite_scene(6, 'yard', LEGACY_SUITE) == generate_scene(6, 'yard')
    diverse['waypoint_limits_m'][0] = 0
    assert PLANNER_SETTINGS['waypoint_limits_m'][0] == 2.


def test_twenty_genuine_geometries_and_independent_seeded_appearance():
    digests = set()
    for family in DIVERSE_FAMILIES:
        scene = generate_suite_scene(41, family)
        assert scene == generate_suite_scene(41, family)
        second = generate_suite_scene(42, family)
        assert scene.start != second.start and scene.goal != second.goal
        assert scene.obstacles != second.obstacles
        assert scene_appearance(41, family) == scene_appearance(41, family)
        assert scene_appearance(41, family) != scene_appearance(42, family)
        geometry = sorted((obj.kind, obj.x, obj.y, obj.half_x, obj.half_y, obj.height)
                          for obj in scene.obstacles)
        digests.add(hashlib.sha256(json.dumps(geometry).encode()).hexdigest())
        # Every variant requires avoiding physical geometry on its direct path.
        assert not segment_clear(scene.start, scene.goal, scene, .4)
    assert len(digests) == 20


@pytest.mark.parametrize('family', DIVERSE_FAMILIES)
def test_routes_across_wider_seed_range(family):
    for seed in (0, 1, 2, 3, 4, 41, 1017, 9999):
        scene = generate_suite_scene(seed, family)
        route = plan_route(scene, clearance=.4)
        assert not segment_clear(scene.start, scene.goal, scene, .4)
        assert all(segment_clear(a, b, scene, .4) for a, b in zip(route, route[1:]))


PHYSICAL_CASES = [(family, band+index) for band in (1000, 2000)
                  for index, family in enumerate(DIVERSE_FAMILIES)]


@pytest.mark.parametrize('family,seed', PHYSICAL_CASES)
def test_all_twenty_variants_complete_noisy_physical_flights(family, seed):
    with PlannerEnv(family=family, suite=DIVERSE_SUITE, max_steps=4800) as env:
        obs, tracker = env.reset(seed), WaypointTracker()
        rng = np.random.default_rng(seed+73091)
        assert obs['frame'].shape == (224, 224, 3)
        assert set(obs) == {'frame', 'state', 'timestamp', 'frame_timestamp', 'planner_due'}
        assert env.scene_version == DIVERSE_SUITE
        assert len(env.obstacle_ids) >= len(env.scene.obstacles)
        while True:
            if obs['planner_due']:
                assert obs['frame_timestamp'] == obs['timestamp']
                labels = expert_waypoints(env)
                previous = env.raw[:2].copy()
                for offset in labels:
                    point = env.raw[:2]+offset[:2]
                    assert segment_clear(previous, point, env.scene, .35)
                    previous = point
                tracker.set_plan(labels, obs['state'])
            action = tracker.action(obs['state'])
            action[:3] += rng.normal(0., .025, 3)
            obs, _, terminated, truncated, info = env.step(action)
            if terminated or truncated:
                break
        assert info['success'], (family, seed, info)
        assert not info['collision'] and not info['out_of_bounds']
        assert not info['altitude_violation']
        assert info['simulation_time'] == pytest.approx(info['steps']/80)
        assert info['camera_renders'] == 1+info['steps']//8
