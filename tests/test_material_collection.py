"""Material-only physical proofs and unchanged atomic DAgger array semantics."""
from copy import deepcopy
import json

import numpy as np
import pytest

from drone_nav import material_collection as data
from drone_nav.material_profile import PROFILE_VERSION, material_assignment, profile_metadata, canonical_hash, luminance
from drone_nav.material_env import MaterialEnv, environment_metadata
from drone_nav.planner_sim import PlannerEnv, planner_settings
from drone_nav.scene_suite import DIVERSE_SUITE


def test_material_streams_are_seeded_independent_and_contrast_bounded():
    for seed in (1, 2, 3, 7):
        value = material_assignment(seed)
        assert value == material_assignment(seed)
        assert value != material_assignment(seed + 1000)
        assert len({tuple(color) for color in value['obstacle_rgba']}) > 150
        assert len({tuple(color) for color in value['crown_rgba']}) > 150
        ground = luminance(value['ground_rgba'])
        assert all(abs(luminance(color) - ground) >= .18 for color in value['obstacle_rgba'])
        assert all(abs(luminance(color) - ground) >= .15 for color in value['crown_rgba'])
        assert abs(luminance(value['goal_rgba']) - ground) >= .23
        assert value['obstacle_rgba'] != value['crown_rgba']
        assert all(0 <= channel <= 1 for key, colors in value.items()
                   for color in (colors if key.endswith('_rgba') and isinstance(colors[0], list) else [colors])
                   for channel in color)
    original = profile_metadata()
    original['goal_hsv_ranges'][0][0] = 99
    assert profile_metadata()['goal_hsv_ranges'][0][0] == 0
    with pytest.raises(ValueError):
        material_assignment(True)


def test_balanced_fresh_geometry_and_appearance_splits_and_reservation_audit():
    train, validation = data.pilot_plan('train', [100000]), data.pilot_plan('validation', [100000])
    assert len(train['episodes']) == 40 and len(validation['episodes']) == 20
    for value, expected_count in ((train, 2), (validation, 1)):
        assert all(sum(item['family'] == family for item in value['episodes']) == expected_count
                   for family in data.DIVERSE_FAMILIES)
        assert sum(item['scene_perturbation'] is not None for item in value['episodes']) == len(value['episodes']) // 2
        assert all(item['mode'] == 'student' for item in value['episodes'])
    assert {item['seed'] for item in train['episodes']}.isdisjoint(item['seed'] for item in validation['episodes'])
    assert len({item['appearance_seed'] for value in (train, validation) for item in value['episodes']}) == 60
    with pytest.raises(ValueError, match='overlap'):
        data.pilot_plan('train', [840000])
    assert data.checkpoint_scene_seeds({'optimizer': {0: {'step': 2}}, 'ancestor': [
        {'train_scene_seeds': [840001]}, {'episodes': [{'family': 'x', 'seed': 940002}]}]}) == {840001, 940002}


@pytest.mark.parametrize('family,seed', [('orchard_rows', 840000), ('crate_yard', 840004)])
def test_actual_material_render_before_first_frame_preserves_physics_and_teacher(family, seed):
    pytest.importorskip('pybullet')
    from drone_nav.recovery_teacher import RecoveryTeacher
    with PlannerEnv(family=family, suite=DIVERSE_SUITE, max_steps=8) as old:
        with MaterialEnv(appearance_seed=982341, family=family, max_steps=8) as new:
            first, changed = old.reset(seed), new.reset(seed)
            assert old.scene == new.scene and new.camera_renders == old.camera_renders == 1
            np.testing.assert_array_equal(old.raw, new.raw)
            np.testing.assert_array_equal(first['state'], changed['state'])
            assert not np.array_equal(first['frame'], changed['frame'])
            assert set(changed) == {'frame', 'state', 'timestamp', 'frame_timestamp', 'planner_due'}
            expected = material_assignment(982341)
            assert new.appearance == expected
            # Test actual object/crown/goal visuals, not just metadata.
            p, cursor = new.p, 0
            rgba = lambda ident: p.getVisualShapeData(ident, physicsClientId=new.client)[0][7]
            for index, obstacle in enumerate(new.scene.obstacles):
                if obstacle.kind == 'tree':
                    np.testing.assert_allclose(rgba(new.obstacle_ids[cursor]), expected['crown_rgba'][index], atol=1e-7)
                    cursor += 1
                np.testing.assert_allclose(rgba(new.obstacle_ids[cursor]), expected['obstacle_rgba'][index], atol=1e-7)
                cursor += 1
            np.testing.assert_allclose(rgba(new._material_goal_id), expected['goal_rgba'], atol=1e-7)
            old_teacher, new_teacher = RecoveryTeacher(old.scene), RecoveryTeacher(new.scene)
            for _ in range(8):
                a, _ = old_teacher.waypoints(old.raw[:3])
                b, _ = new_teacher.waypoints(new.raw[:3])
                np.testing.assert_array_equal(a, b)
                action = np.array([.04, -.02, 0., .01], np.float32)
                left, right = old.step(action), new.step(action)
                np.testing.assert_array_equal(old.raw, new.raw)
                np.testing.assert_array_equal(left[0]['state'], right[0]['state'])
                assert new.appearance == expected
                assert right[4]['materials_sha256'] == canonical_hash(expected)
            new.reset(seed)
            assert new.appearance == expected and new.camera_renders == 1
    old_metadata = planner_settings(DIVERSE_SUITE)
    actual = environment_metadata()
    assert {key for key in old_metadata if old_metadata[key] != actual[key]} == {'appearance_version'}
    assert actual['appearance_version'] == PROFILE_VERSION


class TinyMaterialActor:
    seen_actions = []
    def reset(self):
        pass
    def predict(self, frame, state, action9):
        assert frame.shape == (224, 224, 3) and state.shape == (13,) and action9.shape == (9,)
        type(self).seen_actions.append(action9.copy())
        return np.tile([.3, .1, 0.], (3, 1)).astype(np.float32)


class TinyMaterialTeacher:
    def __init__(self, scene, clearance=.35):
        pass
    def waypoints(self, position):
        valid = position[0] <= .001
        return np.tile([-.2, 0., 0.], (3, 1)).astype(np.float32), {
            'valid': bool(valid), 'reason': 'canonical_route' if valid else 'unsafe_origin'}


class TinyMaterialEnv:
    def __init__(self, *, appearance_seed, family, max_steps, suite, **kwargs):
        self.max_steps, self.steps, self.scene = max_steps, 0, object()
        self.raw = np.zeros(16, np.float64)
        self.materials_sha256 = canonical_hash(material_assignment(appearance_seed))
    def __enter__(self): return self
    def __exit__(self, *args): pass
    def obs(self):
        state = np.zeros(13, np.float32)
        state[:3] = np.array([2., 1., 1.]) - self.raw[:3]
        state[3:6], state[12] = self.raw[10:13], self.raw[2]
        return {'frame': np.full((224, 224, 3), self.steps // 8, np.uint8), 'state': state,
                'timestamp': self.steps / 80, 'planner_due': self.steps % 8 == 0}
    def reset(self, seed):
        self.raw[:] = 0
        self.raw[2], self.steps = 1., 0
        return self.obs()
    def step(self, action):
        self.raw[:3] += np.asarray(action[:3]) / 80.
        self.raw[10:13] = action[:3]
        self.steps += 1
        return self.obs(), 0., False, self.steps >= self.max_steps, {'success': False, 'steps': self.steps,
            'material_profile_version': PROFILE_VERSION, 'materials_sha256': self.materials_sha256}


def collect_tiny_material(tmp_path, name='train', *, split='train', **kwargs):
    parent, reservations = tmp_path / 'parent.pt', tmp_path / 'reservations.json'
    if not parent.exists(): parent.write_bytes(b'immutable-test-only-policy')
    if not reservations.exists(): reservations.write_text('[100000,500000]')
    return data.collect_material_dataset(tmp_path / name, data.pilot_plan(split, [100000, 500000]), parent,
        expected_parent_sha256=data.base.file_hash(parent), split=split, reservations_path=reservations,
        _test_mode=True, _actor_factory=TinyMaterialActor, _env_factory=TinyMaterialEnv,
        _teacher_factory=TinyMaterialTeacher, **kwargs)


def test_atomic_writer_causal_actions_invalid_masks_and_material_metadata(tmp_path):
    TinyMaterialActor.seen_actions = []
    path = collect_tiny_material(tmp_path, max_new_episodes=1)
    value = data.validate_material_manifest(path, require_complete=False)
    assert value['status'] == 'collecting' and not value['production_eligible']
    episode = value['episodes'][0]
    arrays = {key: np.load(path.parent / episode[key]) for key in data.base.ARRAY_SPECS}
    np.testing.assert_array_equal(arrays['endpoint_masks'], arrays['expert_valid'])
    np.testing.assert_array_equal(arrays['action_counts'], [8, 8, 1])
    assert not arrays['expert_valid'].all()
    np.testing.assert_array_equal(TinyMaterialActor.seen_actions[0], np.zeros(9, np.float32))
    np.testing.assert_array_equal(TinyMaterialActor.seen_actions[1],
        data.base.previous_interval_action9(arrays['executed_commands'], arrays['action_counts'], 1))
    assert episode['material_assignment'] == material_assignment(episode['appearance_seed'])
    raw_sha = episode['hashes']['frames']
    # Simulate interruption after the base atomic episode commit, before material metadata finalization.
    bare = {key: value for key, value in episode.items() if key not in (
        'appearance_seed', 'material_profile_version', 'materials_sha256', 'material_assignment', 'material_source_hashes')}
    data.base.atomic_json(path.parent / episode['episode_id'] / 'episode.json', bare)
    collect_tiny_material(tmp_path, resume=True, max_wall_seconds=.000001)
    healed = data.validate_material_manifest(path, require_complete=False)
    assert healed['episodes'][0]['hashes']['frames'] == raw_sha
    assert len(healed['episodes']) == 1


def test_full_tiny_split_and_profile_source_tamper_fail_closed(tmp_path):
    path = collect_tiny_material(tmp_path)
    value = data.validate_material_manifest(path)
    assert value['status'] == 'complete' and len(value['episodes']) == 40
    assert value['collection']['environment_metadata'] == environment_metadata()
    snapshot = path.parent / 'source-snapshot' / 'material_profile.py'
    snapshot.write_text(snapshot.read_text() + '\n# tampered\n')
    with pytest.raises(ValueError, match='snapshot'):
        data.validate_material_manifest(path)


def test_resume_and_plan_mutations_do_not_change_committed_flights(tmp_path, monkeypatch):
    path = collect_tiny_material(tmp_path, max_new_episodes=1)
    source = data.material_source_identity()
    monkeypatch.setattr(data, 'material_source_identity', lambda: {**source, 'material_profile.py': 'f' * 64})
    with pytest.raises(ValueError, match='resume'):
        collect_tiny_material(tmp_path, resume=True, max_new_episodes=1)
    assert len(json.loads(path.read_text())['episodes']) == 1
    changed = deepcopy(data.pilot_plan('train', []))
    changed['episodes'][0]['appearance_seed'] += 1
    with pytest.raises(ValueError, match='predeclared'):
        data._validate_plan(changed, 'train', [])
