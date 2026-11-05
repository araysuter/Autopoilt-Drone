"""Palette intervention proofs only; no policies, GPU jobs or flight datasets."""
from copy import deepcopy
import json

import numpy as np
import pytest

from drone_nav import appearance_control as diagnostic
from drone_nav.novel_scene_suite import make_manifest, canonical_sha256, shifted_appearance
from drone_nav.novel_scene_env import NovelSceneEnv
from drone_nav.planner_sim import PlannerEnv
from drone_nav.scene_suite import scene_appearance


def manifest():
    return make_manifest('development', [400000, 500000])


def test_only_the_predeclared_base_unreflected_development_subset():
    cases = diagnostic.selected_cases(manifest())
    assert [case['index'] for case in cases] == [0, 4, 8, 12, 16, 20, 24, 28, 32, 36, 40, 44]
    assert all(not case['mirror_y'] and case['geometry_perturbation'] is None for case in cases)
    assert all(sum(case['palette'] == palette for case in cases) == 4
               for palette in ('cool_bright', 'warm_bright', 'light_ground_dark_obstacles'))
    with pytest.raises(ValueError, match='development'):
        diagnostic.selected_cases(make_manifest('held_out', []))
    with pytest.raises(ValueError, match='12 development'):
        diagnostic.OriginalAppearanceEnv(manifest=manifest(), case_index=1)


@pytest.mark.parametrize('index', diagnostic.INDICES)
def test_actual_cpu_same_layout_state_physics_and_camera_but_original_rgb(index):
    pytest.importorskip('pybullet')
    value = manifest()
    case = value['cases'][index]
    with NovelSceneEnv(manifest=value, case_index=index, max_steps=8) as shifted:
        with diagnostic.OriginalAppearanceEnv(manifest=value, case_index=index, max_steps=8) as original:
            left, right = shifted.reset(case['seed']), original.reset(case['seed'])
            assert shifted.scene == original.scene
            assert shifted.geometry_sha256 == original.geometry_sha256
            np.testing.assert_array_equal(shifted.raw, original.raw)
            np.testing.assert_array_equal(left['state'], right['state'])
            assert not np.array_equal(left['frame'], right['frame'])
            assert shifted.camera_renders == original.camera_renders == 1
            assert set(right) == {'frame', 'state', 'timestamp', 'frame_timestamp', 'planner_due'}
            expected = scene_appearance(case['seed'], case['family'])
            assert original.appearance == expected
            with PlannerEnv(family=case['family'], suite='diverse20-v1', max_steps=8) as plain:
                plain_obs = plain.reset(case['seed'])
                np.testing.assert_array_equal(right['frame'], plain_obs['frame'])
                np.testing.assert_array_equal(original.raw, plain.raw)
            assert canonical_sha256(original.appearance) != canonical_sha256(shifted_appearance(value, index))
            # Verify actual renderer colors, including tree crowns, not only metadata.
            p, cursor = original.p, 0
            rgba = lambda ident: p.getVisualShapeData(ident, physicsClientId=original.client)[0][7]
            for object_index, obstacle in enumerate(original.scene.obstacles):
                if obstacle.kind == 'tree':
                    np.testing.assert_allclose(rgba(original.obstacle_ids[cursor]), expected['tree_rgba'], atol=1e-7)
                    cursor += 1
                np.testing.assert_allclose(rgba(original.obstacle_ids[cursor]),
                    expected['obstacle_rgba'][object_index % len(expected['obstacle_rgba'])], atol=1e-7)
                cursor += 1
            assert cursor == len(original.obstacle_ids)
            ids = {p.getBodyUniqueId(i, physicsClientId=original.client)
                   for i in range(p.getNumBodies(physicsClientId=original.client))}
            extras = ids - set(original.obstacle_ids) - {int(x) for x in original.aviary.DRONE_IDS}
            goals = [ident for ident in extras if not p.getCollisionShapeData(ident, -1, physicsClientId=original.client)]
            assert len(goals) == 1
            np.testing.assert_allclose(rgba(goals[0]), expected['goal_rgba'], atol=1e-7)
            grounds = extras - set(goals)
            assert len(grounds) == 1
            np.testing.assert_allclose(rgba(next(iter(grounds))), expected['ground_rgba'], atol=1e-7)
            # Identical public commands preserve physical state/timing despite color changes.
            for _ in range(8):
                a = np.array([.05, -.03, 0., .02], np.float32)
                l = shifted.step(a)
                r = original.step(a)
                np.testing.assert_array_equal(shifted.raw, original.raw)
                np.testing.assert_array_equal(l[0]['state'], r[0]['state'])
                assert l[0]['timestamp'] == r[0]['timestamp']
                assert shifted.camera_renders == original.camera_renders


def test_source_revision_may_change_only_when_all_original_bytes_match():
    left = {'adapter_source_sha256': {'env.py': 'a' * 64}, 'cli_sha256': 'b' * 64,
            'legacy_source': {'git_revision': '1' * 40, 'source_sha256': {'model.py': 'c' * 64}}}
    right = deepcopy(left)
    right['legacy_source']['git_revision'] = '2' * 40
    assert diagnostic.same_novel_source_bytes(left, right)
    right['legacy_source']['source_sha256']['model.py'] = 'd' * 64
    assert not diagnostic.same_novel_source_bytes(left, right)
    assert not diagnostic.same_novel_source_bytes({}, {})


def test_partial_benchmark_is_rejected_before_any_control_environment(tmp_path):
    (tmp_path / 'frozen-plan.json').write_text('{}')
    (tmp_path / 'novel-development.json').write_text(json.dumps({'status': 'partial'}))
    (tmp_path / 'parent-evaluation.json').write_text('{}')
    with pytest.raises(ValueError, match='entire verified'):
        diagnostic.bind_completed_benchmark(tmp_path, manifest(), {})


def test_completed_benchmark_binding_and_changed_carrier_rejection(tmp_path):
    value = manifest()
    source = {'adapter_source_sha256': {'env.py': 'a' * 64}, 'cli_sha256': 'b' * 64,
              'legacy_source': {'git_revision': '1' * 40, 'source_sha256': {'model.py': 'c' * 64}}}
    checkpoint = tmp_path / 'checkpoints' / 'parent.pt'
    checkpoint.parent.mkdir()
    checkpoint.write_bytes(b'fixture-not-a-loaded-checkpoint')
    carrier_sha = diagnostic.file_sha256(checkpoint)
    plan = {'schema': 'novel48-runtime-comparison-v1', 'source': source,
            'manifest_reference': {'content_sha256': canonical_sha256(value)},
            'policies': {'parent': {'sha256': carrier_sha}}}
    plan_path = tmp_path / 'frozen-plan.json'
    plan_path.write_text(json.dumps(plan))
    plan_sha = diagnostic.file_sha256(plan_path)
    rows = []
    for case in value['cases']:
        row = {**case, 'mode': 'normal', 'complete': True, 'success': True, 'collision': False,
               'out_of_bounds': False, 'timeout': False, 'geometry_sha256': 'd' * 64,
               'appearance_sha256': canonical_sha256(shifted_appearance(value, case['index']))}
        row['row_sha256'] = diagnostic.novel._row_hash(row)
        rows.append(row)
    flags = {key: True for key in ('checkpoint_unchanged', 'source_unchanged',
                                  'frozen_parent_unchanged', 'learned_weights_unchanged')}
    parent = {**flags, 'schema': diagnostic.novel.SCHEMA, 'identity': {'checkpoint_sha256': carrier_sha},
        'status': 'complete', 'completed_episodes': 48, 'episodes': rows, 'policy': 'frozen_parent',
        'evaluated_policy_checkpoint_sha256': diagnostic.PARENT_SHA256, 'checkpoint_sha256': carrier_sha,
        'verification_status': 'verified', 'evaluation_role': 'development', 'unseen_test_claim': False,
        'scene_suite': diagnostic.SUITE, 'manifest_content_sha256': canonical_sha256(value),
        'device': 'mps', 'mps_fallback': False, 'source_identity': source, 'aggregation': {'plan_sha256': plan_sha}}
    (tmp_path / 'parent-evaluation.json').write_text(json.dumps(parent))
    summary = {**flags, 'schema': 'novel48-development-comparison-v1', 'status': 'complete',
        'verification_status': 'verified', 'evaluation_role': 'development', 'scene_suite': diagnostic.SUITE,
        'requested_episodes': 48, 'candidate': {'completed_episodes': 48}, 'parent': {'completed_episodes': 48},
        'validation_best': {'completed_episodes': 48}, 'plan_sha256': plan_sha}
    (tmp_path / 'novel-development.json').write_text(json.dumps(summary))
    result = diagnostic.bind_completed_benchmark(tmp_path, value, source)
    assert set(result['paired_shifted_rows']) == set(diagnostic.INDICES)
    assert result['carrier_checkpoint']['sha256'] == carrier_sha
    checkpoint.write_bytes(b'changed')
    with pytest.raises(ValueError, match='carrier'):
        diagnostic.bind_completed_benchmark(tmp_path, value, source)
