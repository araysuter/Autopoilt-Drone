"""Predeclared development and sealed-final scene descriptors, separate from training.

Descriptors do not materialize final geometry. Existing scene generators and the
RGB/state/action/waypoint tensor contract remain unchanged.
"""
from __future__ import annotations

from collections import Counter
from dataclasses import replace
import hashlib
import json
from pathlib import Path
import random

from .scene_suite import DIVERSE_FAMILIES, DIVERSE_SUITE, CORRECTIVE_PERTURBATION, generate_suite_scene

SUITE = 'novel48-layout-color-v1'
SCHEMA = 'novel48-manifest-v1'
DEVELOPMENT_SEEDS = tuple(range(960000, 960048))
FINAL_SEEDS = tuple(range(970000, 970048))
PROTECTED_FINAL_SEEDS = tuple(range(700120, 700200))
PALETTES = ('cool_bright', 'warm_bright', 'light_ground_dark_obstacles')
_EXTRA_FAMILIES = ('crate_yard', 'side_switch', 'offset_corridor', 'cross_streets',
                   'central_islands', 'double_chicane', 'stepped_walls', 'mixed_columns')
_RECIPE = {'base_suite': DIVERSE_SUITE, 'geometry': '24_base_and_24_corrective_unique_seeds',
           'transform': '24_exact_y_reflections', 'appearance': 'three_shifted_palettes_v1',
           'camera': 'unchanged_body_forward_90deg_rgb224_jpeg85',
           'physics_hz': 240, 'tracker_hz': 80, 'planner_hz': 10,
           'student_inputs': ['rgb224_uint8', 'state13', 'previous_interval_action9'],
           'families': '20_existing_families_twice_plus_8_predeclared_extra_cases'}


def canonical_sha256(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()).hexdigest()


def file_sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def checked_seeds(values):
    if (not isinstance(values, (list, tuple, set))
            or any(type(seed) is not int or seed < 0 for seed in values)):
        raise ValueError('Scene exclusions must be nonnegative integer seeds')
    return set(values)


def make_manifest(role, excluded_scene_seeds):
    """Create descriptors only, including for sealed final; never generate a scene."""
    if role not in ('development', 'held_out'):
        raise ValueError('Choose development or held_out')
    excluded = checked_seeds(excluded_scene_seeds) | set(PROTECTED_FINAL_SEEDS)
    own = DEVELOPMENT_SEEDS if role == 'development' else FINAL_SEEDS
    if excluded & set(own):
        raise ValueError('New suite seeds overlap supplied historical/training reservations')
    families = list(DIVERSE_FAMILIES) * 2 + list(_EXTRA_FAMILIES)
    random.Random(41519 if role == 'development' else 41639).shuffle(families)
    cases = []
    for index, (seed, family) in enumerate(zip(own, families)):
        case = {'case_id': f'{role}-{index:02d}', 'index': index, 'seed': seed,
                'family': family, 'geometry_perturbation': CORRECTIVE_PERTURBATION if index % 2 else None,
                'mirror_y': bool((index // 2) % 2), 'palette': PALETTES[index % 3]}
        case['descriptor_sha256'] = canonical_sha256(case)
        cases.append(case)
    return {'schema': SCHEMA, 'scene_suite': SUITE, 'evaluation_role': role,
            'sealed': role == 'held_out', 'scene_recipe': dict(_RECIPE),
            'case_count': 48, 'cases': cases,
            'development_scene_seeds': list(DEVELOPMENT_SEEDS),
            'reserved_test_scene_seeds': list(FINAL_SEEDS),
            'protected_existing_final_scene_seeds': list(PROTECTED_FINAL_SEEDS),
            'excluded_scene_seeds': sorted(excluded),
            'excluded_scene_seeds_sha256': canonical_sha256(sorted(excluded)),
            'family_counts': dict(sorted(Counter(families).items())),
            'geometry_generated': False,
            'iteration_policy': 'development_reused_for_selection;final_once_after_root_freezes_candidate;'
                                'any_test_used_for_tuning_becomes_development;new_tests_require_new_version'}


def validate_manifest(manifest):
    if not isinstance(manifest, dict):
        raise ValueError('Manifest must be an object')
    expected = make_manifest(manifest.get('evaluation_role'), manifest.get('excluded_scene_seeds'))
    if manifest != expected:
        raise ValueError('Manifest differs from the predeclared versioned suite')
    return manifest


def _check_access(manifest, frozen_candidate_sha256):
    validate_manifest(manifest)
    if manifest['sealed'] and (not isinstance(frozen_candidate_sha256, str)
            or len(frozen_candidate_sha256) != 64
            or any(c not in '0123456789abcdef' for c in frozen_candidate_sha256)):
        raise ValueError('Sealed final geometry requires an explicitly frozen candidate SHA256')


def materialize_scene(manifest, case_index, *, frozen_candidate_sha256=None):
    _check_access(manifest, frozen_candidate_sha256)
    if type(case_index) is not int or not 0 <= case_index < 48:
        raise ValueError('Case index must be 0..47')
    case = manifest['cases'][case_index]
    scene = generate_suite_scene(case['seed'], case['family'], DIVERSE_SUITE, case['geometry_perturbation'])
    if case['mirror_y']:
        scene = replace(scene, start=(scene.start[0], -scene.start[1]), goal=(scene.goal[0], -scene.goal[1]),
                        obstacles=tuple(replace(obstacle, y=-obstacle.y) for obstacle in scene.obstacles))
    return scene


def geometry_sha256(scene):
    """Ignore seed and insertion order so duplicate actual layouts are detectable."""
    return canonical_sha256({'bounds': scene.bounds, 'start': scene.start, 'goal': scene.goal,
        'obstacles': sorted((obj.kind, obj.x, obj.y, obj.half_x, obj.half_y, obj.height) for obj in scene.obstacles)})


def shifted_appearance(manifest, case_index, *, frozen_candidate_sha256=None):
    _check_access(manifest, frozen_candidate_sha256)
    case = manifest['cases'][case_index]
    floor, obstacle, tree, goal = {
        'cool_bright': ((.08, .12, .45), (.75, .90, .95), (.55, .70, .95), (.95, .20, .80)),
        'warm_bright': ((.55, .12, .08), (.95, .80, .12), (.80, .55, .12), (.10, .80, .90)),
        'light_ground_dark_obstacles': ((.72, .72, .72), (.12, .12, .16), (.42, .15, .52), (.05, .55, .85)),
    }[case['palette']]
    rng = random.Random(case['seed'] * 919 + 8723)
    def vary(color):
        return [max(.03, min(.97, channel + rng.uniform(-.025, .025))) for channel in color] + [1.]
    return {'ground_rgba': [*floor, 1.], 'base_rgba': [*obstacle, 1.],
            'tree_rgba': [*tree, 1.], 'goal_rgba': [*goal, 1.],
            'obstacle_rgba': [vary(obstacle) for _ in range(160)]}


def suite_environment_metadata():
    from .planner_sim import planner_settings
    result = planner_settings(DIVERSE_SUITE)
    result.update(scene_suite=SUITE, scene_version=SUITE,
                  appearance_version='three_shifted_palettes_v1',
                  evaluation_geometry_version='base_corrective_y_reflection_v1')
    return result


def qualify_static(manifest, *, frozen_candidate_sha256=None):
    """Teacher-only static route checks; not physical expert-flight certification."""
    import numpy as np
    from .recovery_teacher import RecoveryTeacher
    from .scenes import plan_route, segment_clear
    _check_access(manifest, frozen_candidate_sha256)
    rows = []
    for case in manifest['cases']:
        scene = materialize_scene(manifest, case['index'], frozen_candidate_sha256=frozen_candidate_sha256)
        route = plan_route(scene, clearance=.4)
        if not all(segment_clear(a, b, scene, .4) for a, b in zip(route, route[1:])):
            raise ValueError(f'Unsafe grid route for {case["case_id"]}')
        teacher = RecoveryTeacher(scene)
        # Nine sampled locations are not a continuous-square certificate.
        for dx in (-.12, 0., .12):
            for dy in (-.12, 0., .12):
                _, status = teacher.waypoints(np.r_[np.asarray(scene.start) + [dx, dy], 1.])
                if not status['valid']:
                    raise ValueError(f'No safe teacher route for {case["case_id"]}: {status}')
        offset = np.random.default_rng(case['seed']).uniform(-.12, .12, 3)
        if case['mirror_y']:
            offset[1] = -offset[1]
        _, actual = teacher.waypoints(np.r_[np.asarray(scene.start) + offset[:2], 1. + np.clip(offset[2], -.1, .1)])
        if not actual['valid']:
            raise ValueError(f'Unsafe actual seeded spawn for {case["case_id"]}: {actual}')
        rows.append({'case_id': case['case_id'], 'seed': case['seed'], 'family': case['family'],
                     'geometry_sha256': geometry_sha256(scene), 'grid_route_vertices': len(route),
                     'sampled_teacher_spawn_checks': 9, 'actual_seeded_spawn_checked': True, 'static_reachable': True})
    if len({row['geometry_sha256'] for row in rows}) != 48:
        raise ValueError('Duplicate concrete layouts in suite')
    return {'schema': 'novel48-static-qualification-v1', 'scene_suite': SUITE,
            'evaluation_role': manifest['evaluation_role'], 'manifest_sha256': canonical_sha256(manifest),
            'status': 'complete', 'cases': rows,
            'physical_teacher_flights_verified': False, 'student_evaluation_performed': False}
