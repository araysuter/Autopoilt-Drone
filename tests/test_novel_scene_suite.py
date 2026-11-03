"""New scene protocol, causal input boundary and strict old-source compatibility.

No test generates, renders, or qualifies the actual sealed-final scenes.
"""
from copy import deepcopy
from datetime import datetime, timezone
import json

import numpy as np
import pytest

from drone_nav import novel_scene_suite as suite
from drone_nav import novel_scene_evaluate as evaluation
from drone_nav.scene_suite import DIVERSE_FAMILIES, DIVERSE_SUITE, generate_suite_scene, scene_appearance


def manifest(role='development'):
    return suite.make_manifest(role, [400000, 500000, 810000, 910000, 650040, 700000])


def test_descriptors_are_deterministic_balanced_and_disjoint_without_opening_final(monkeypatch):
    monkeypatch.setattr(suite, 'generate_suite_scene', lambda *args: pytest.fail('Descriptor creation opened geometry'))
    development, final = manifest(), manifest('held_out')
    assert development == manifest()
    assert suite.validate_manifest(final) == final
    assert {row['seed'] for row in development['cases']} == set(range(960000, 960048))
    assert {row['seed'] for row in final['cases']} == set(range(970000, 970048))
    for value in (development, final):
        assert len(value['cases']) == 48 and len({row['case_id'] for row in value['cases']}) == 48
        assert set(value['family_counts']) == set(DIVERSE_FAMILIES)
        assert set(value['family_counts'].values()) == {2, 3}
        assert sum(row['geometry_perturbation'] is not None for row in value['cases']) == 24
        assert sum(row['mirror_y'] for row in value['cases']) == 24
        assert all(sum(row['palette'] == palette for row in value['cases']) == 16 for palette in suite.PALETTES)
        assert set(range(700120, 700200)) <= set(value['excluded_scene_seeds'])
        assert not value['geometry_generated']


def test_conflicting_reservations_and_tampered_descriptors_fail():
    with pytest.raises(ValueError, match='overlap'):
        suite.make_manifest('development', [960000])
    # Previously consumed new-development seeds must be representable in final provenance.
    assert suite.make_manifest('held_out', [960000])['excluded_scene_seeds'][0] != 970000
    value = manifest()
    value['cases'][0]['palette'] = 'unregistered_palette'
    with pytest.raises(ValueError, match='predeclared'):
        suite.validate_manifest(value)
    with pytest.raises(ValueError, match='integer'):
        suite.make_manifest('development', [True])


def test_final_access_fails_before_generator_or_appearance(monkeypatch):
    monkeypatch.setattr(suite, 'generate_suite_scene', lambda *args: pytest.fail('Sealed geometry was opened'))
    final = manifest('held_out')
    with pytest.raises(ValueError, match='frozen candidate'):
        suite.materialize_scene(final, 0)
    with pytest.raises(ValueError, match='frozen candidate'):
        suite.shifted_appearance(final, 0)
    with pytest.raises(ValueError, match='frozen candidate'):
        suite.qualify_static(final)


def test_all_development_geometry_reachable_and_actual_spawn_safe():
    value = manifest()
    result = suite.qualify_static(value)
    assert result['status'] == 'complete'
    assert len({row['geometry_sha256'] for row in result['cases']}) == 48
    assert sum(row['sampled_teacher_spawn_checks'] for row in result['cases']) == 432
    assert all(row['actual_seeded_spawn_checked'] for row in result['cases'])
    assert not result['physical_teacher_flights_verified'] and not result['student_evaluation_performed']


def test_color_change_does_not_change_geometry_and_reflection_is_exact():
    value = manifest()
    for index in (0, 1, 2, 3):
        case = value['cases'][index]
        original = generate_suite_scene(case['seed'], case['family'], DIVERSE_SUITE, case['geometry_perturbation'])
        actual = suite.materialize_scene(value, index)
        assert actual == suite.materialize_scene(value, index)
        assert actual.start == (original.start[0], -original.start[1] if case['mirror_y'] else original.start[1])
        for left, right in zip(original.obstacles, actual.obstacles):
            assert left.x == right.x and left.half_x == right.half_x and left.height == right.height
            assert right.y == (-left.y if case['mirror_y'] else left.y)
        assert suite.shifted_appearance(value, index) != scene_appearance(case['seed'], case['family'])


def test_actual_cpu_render_contract_and_appearance_shift_only_for_base_case():
    pytest.importorskip('pybullet')
    from drone_nav.novel_scene_env import NovelSceneEnv
    from drone_nav.planner_sim import PlannerEnv, planner_settings
    value = manifest()
    case = value['cases'][0]  # Base geometry, not reflected; color is the only adapter change.
    with NovelSceneEnv(manifest=value, case_index=0, max_steps=8) as new:
        shifted = new.reset(case['seed'])
        new_scene, new_pose = new.scene, new.raw.copy()
    with PlannerEnv(family=case['family'], suite=DIVERSE_SUITE, max_steps=8) as old:
        previous = old.reset(case['seed'])
        assert old.scene == new_scene
        np.testing.assert_array_equal(old.raw, new_pose)
    np.testing.assert_array_equal(shifted['state'], previous['state'])
    assert not np.array_equal(shifted['frame'], previous['frame'])
    assert shifted['frame'].shape == (224, 224, 3) and shifted['frame'].dtype == np.uint8
    assert set(shifted) == {'frame', 'state', 'timestamp', 'frame_timestamp', 'planner_due'}
    original = planner_settings(DIVERSE_SUITE)
    changed = suite.suite_environment_metadata()
    assert {key for key in original if original[key] != changed[key]} == {'scene_suite', 'scene_version', 'appearance_version'}


class FakeEnv:
    dt, substeps = 1 / 240, 3
    def __init__(self, *, manifest, case_index, frozen_candidate_sha256, family, max_steps, suite):
        self.case, self.steps, self.max_steps = manifest['cases'][case_index], 0, max_steps
        assert family == self.case['family']
        self.geometry_sha256 = 'c' * 64
        self.appearance = {'only_simulator_knows': 1}
    def __enter__(self):
        return self
    def __exit__(self, *args):
        pass
    def obs(self):
        return {'frame': np.zeros((224, 224, 3), np.uint8), 'state': np.zeros(13, np.float32),
                'timestamp': self.steps / 80, 'frame_timestamp': self.steps // 8 / 10,
                'planner_due': self.steps % 8 == 0}
    def reset(self, seed):
        assert seed == self.case['seed']
        return self.obs()
    def step(self, action):
        self.steps += 1
        return self.obs(), 0., False, self.steps == self.max_steps, {
            'success': False, 'collision': False, 'out_of_bounds': False, 'altitude_violation': False,
            'distance': 1., 'steps': self.steps, 'simulation_time': self.steps / 80}


class Tracker:
    def set_plan(self, plan, state):
        pass
    def action(self, state, dt):
        return np.full(4, .1, np.float32)


class Session:
    def __init__(self):
        self.actions = []
    def reset(self):
        pass
    def set_context_limit(self, value):
        assert value == 128
    def predict(self, frame, state, action9):
        assert frame.shape == (224, 224, 3) and state.shape == (13,) and action9.shape == (9,)
        self.actions.append(action9.copy())
        return np.zeros((3, 3), np.float32)


def test_rollout_keeps_causal_inputs_failure_rows_and_strict_resume():
    session, value, identity = Session(), manifest(), {'checkpoint_sha256': 'a' * 64}
    report = evaluation.evaluate_suite(session, value, identity=identity, env_factory=FakeEnv,
        tracker_factory=Tracker, count=3, max_steps=9)
    assert report['status'] == 'complete' and report['summary']['normal']['timeout'] == 1
    assert report['summary_by_geometry']['base']['completed_episodes'] == 2
    for index in (0, 2, 4):
        np.testing.assert_array_equal(session.actions[index], np.zeros(9, np.float32))
        assert session.actions[index + 1][8] == 1
    assert all(not row['success'] and row['timeout'] for row in report['episodes'])
    json.dumps(report, allow_nan=False, sort_keys=True)
    resumed = evaluation.evaluate_suite(session, value, identity=identity, env_factory=FakeEnv,
        tracker_factory=Tracker, count=3, max_steps=9, previous_report=report)
    assert resumed['resume']['completed_rows_reused'] == 3 and len(session.actions) == 6
    damaged = deepcopy(report)
    damaged['episodes'][0]['success'] = True
    with pytest.raises(ValueError, match='tampered'):
        evaluation.validate_report(damaged, identity, value['cases'][:3])
    with pytest.raises(ValueError, match='identity'):
        evaluation.validate_report(report, {'checkpoint_sha256': 'b' * 64}, value['cases'][:3])


def checkpoint():
    from drone_nav.action_temporal_model import contract_metadata, model_contract
    from drone_nav.planner_sim import planner_settings
    settings = planner_settings(DIVERSE_SUITE)
    identity = {'schema': evaluation.base.TRAINER_V1, 'model_contract': model_contract(128),
        'context_length': 128, 'environment_metadata': settings, 'contract_hash': suite.canonical_sha256(settings),
        'source': {'git_revision': 'a' * 40,
                   'source_sha256': {name: 'e' * 64 for name in evaluation.base.INFERENCE_SOURCE_FILES}}}
    return {'model_contract': model_contract(128), 'checkpoint_type': 'recovery-training', 'resumable': True,
        'model_metadata': {**contract_metadata(128), 'parent_loaded': True,
                          'encoder_sha256': 'b' * 64, 'parent_checkpoint_sha256': 'c' * 64},
        'environment_metadata': settings, 'contract_hash': suite.canonical_sha256(settings),
        'update_evidence': {'frozen_unchanged': True, 'frozen_sha256': 'd' * 64},
        'train_scene_seeds': [400000], 'validation_scene_seeds': [500000],
        'reserved_test_scene_seeds': list(range(700120, 700200)), 'identity': identity}


def test_adapter_preserves_old_checkpoint_source_and_checks_nested_lineage():
    saved, value = checkpoint(), manifest()
    original = deepcopy(saved)
    current = deepcopy(saved['identity']['source'])
    current['git_revision'] = 'f' * 40  # New loader revision; identical inference bytes.
    proof = evaluation.validate_adapter_checkpoint(saved, value, current)
    assert saved == original
    assert proof['base_checkpoint_validation']['evaluation_role'] == 'development'
    assert proof['new_protocol_reservation']['ancestry_and_history_disjoint']
    broken = deepcopy(current)
    broken['source_sha256']['planner_sim.py'] = 'f' * 64
    with pytest.raises(ValueError, match='source differs'):
        evaluation.validate_adapter_checkpoint(saved, value, broken)
    saved['identity']['deep_ancestor'] = {'development_scene_seeds': [960000]}
    reused = evaluation.validate_adapter_checkpoint(saved, value, current)['new_protocol_reservation']
    assert reused['development_overlap'] == [960000] and reused['used_for_selection']
    assert not reused['ancestry_and_history_disjoint'] and reused['training_validation_retired_disjoint']
    saved['identity']['deep_ancestor'] = {'test_selection_scene_seeds': [960000]}
    reused = evaluation.validate_adapter_checkpoint(saved, value, current)['new_protocol_reservation']
    assert reused['test_selection_overlap'] == [960000] and not reused['ancestry_and_history_disjoint']
    saved['identity']['deep_ancestor'] = {'train_used_scene_seeds': [960000]}
    with pytest.raises(ValueError, match='excluded lineage'):
        evaluation.validate_adapter_checkpoint(saved, value, current)


def test_prepare_registration_never_reads_final_on_dev_and_blocks_copied_paths(tmp_path, monkeypatch):
    exclusions = tmp_path / 'excluded.json'
    exclusions.write_text('[400000,500000]')
    root = tmp_path / 'protocol'
    evaluation.main(['prepare', '--exclusions', str(exclusions), '--output-dir', str(root)])
    dev_path = root / 'development-manifest.json'
    value = json.loads(dev_path.read_text())
    source = evaluation.loader_identity()
    original = evaluation.file_sha256
    def guarded(path):
        assert str(path) != str(root / 'held_out-manifest.json'), 'Development read sealed-final file'
        return original(path)
    monkeypatch.setattr(evaluation, 'file_sha256', guarded)
    reference = evaluation.validate_registration(root / 'registration.json', dev_path, value, source)
    assert reference['sha256']
    copied = root / 'copied-development.json'
    copied.write_bytes(dev_path.read_bytes())
    with pytest.raises(ValueError, match='Copied'):
        evaluation.validate_registration(root / 'registration.json', copied, value, source)
    copied_registration = tmp_path / 'copied-registration.json'
    copied_registration.write_bytes((root / 'registration.json').read_bytes())
    with pytest.raises(ValueError, match='canonical'):
        evaluation.validate_registration(copied_registration, dev_path, value, source)


def test_final_freeze_requires_exact_candidate_and_completed_selection_evidence():
    with pytest.raises(ValueError, match='frozen candidate'):
        evaluation.validate_freeze_record({}, manifest('held_out'), 'a' * 64, {}, {})


def test_final_open_is_bound_to_selection_registration_and_one_candidate_without_final_geometry(tmp_path):
    dev, final, identity = manifest(), manifest('held_out'), {'checkpoint_sha256': 'a' * 64}
    # Synthetic environment only: generating a full fake report never creates final scenes.
    report = evaluation.evaluate_suite(Session(), dev, identity=identity, env_factory=FakeEnv,
        tracker_factory=Tracker, max_steps=1)
    report.update(verification_status='verified', evaluated_policy_checkpoint_sha256='a' * 64, policy='learned')
    report_path = tmp_path / 'development-report.json'
    report_path.write_text(json.dumps(report))
    registration = tmp_path / 'registration.json'
    registration.write_text('{}')
    registration_ref = {'path': str(registration), 'sha256': suite.file_sha256(registration)}
    source = {'adapter_source_sha256': {'new.py': 'e' * 64}}
    record = {'schema': 'novel48-candidate-freeze-v1', 'checkpoint_sha256': 'a' * 64,
        'final_manifest_content_sha256': suite.canonical_sha256(final),
        'development_manifest_content_sha256': suite.canonical_sha256(dev),
        'registration_reference': registration_ref, 'loader_identity_sha256': suite.canonical_sha256(source),
        'root_selection_confirmed': True, 'training_stopped': True, 'settings_frozen': True,
        'frozen_at_utc': datetime.now(timezone.utc).isoformat(),
        'development_reports': [{'path': str(report_path), 'sha256': suite.file_sha256(report_path)}]}
    first = evaluation.register_final_open(registration_ref, final, 'a' * 64, record, source)
    second = evaluation.register_final_open(registration_ref, final, 'a' * 64, record, source)
    assert first == second
    with pytest.raises(ValueError, match='frozen candidate'):
        evaluation.register_final_open(registration_ref, final, 'b' * 64, record, source)
    changed = deepcopy(source)
    changed['adapter_source_sha256']['new.py'] = 'f' * 64
    with pytest.raises(ValueError, match='frozen candidate'):
        evaluation.register_final_open(registration_ref, final, 'a' * 64, record, changed)
    # A second selection decision cannot silently reuse the same final namespace.
    changed_record = dict(record, frozen_at_utc=datetime.now(timezone.utc).isoformat())
    with pytest.raises(ValueError, match='already opened'):
        evaluation.register_final_open(registration_ref, final, 'a' * 64, changed_record, source)
