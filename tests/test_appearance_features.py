"""Actual-RGB encoding and explicit material-only compatibility, without a GPU."""
import json
from copy import deepcopy
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest

from drone_nav import appearance_features as material
from drone_nav.material_profile import PROFILE_VERSION, profile_metadata, material_assignment
from drone_nav.planner_sim import planner_settings
from drone_nav.recovery_features import sha256, _canonical
from test_recovery_features import raw_source, encode, ENCODER, anchor


def material_source(root, *, split='train', seed=840000, appearance_seed=2100000):
    source, parent, quality = raw_source(root, split=split, lengths=(5,), base_seed=seed)
    value = json.loads(source.read_text())
    hashes = {'material_profile.py': sha256(Path(material.__file__).parent / 'material_profile.py')}
    value.update(material_dataset_contract=material.MATERIAL_CONTRACT,
                 material_profile_version=PROFILE_VERSION, material_source_hashes=hashes)
    value['collection'].update(material_dataset_contract=material.MATERIAL_CONTRACT,
        material_profile_version=PROFILE_VERSION, material_source_hashes=hashes,
        environment_metadata={**planner_settings('diverse20-v1'), 'appearance_version': PROFILE_VERSION})
    episode = value['episodes'][0]
    assignment = material_assignment(appearance_seed)
    episode.update(appearance_seed=appearance_seed, material_assignment=assignment,
        materials_sha256=_canonical(assignment), material_profile_version=PROFILE_VERSION,
        material_source_hashes=hashes)
    episode['flight_plan_item'] = {key: episode[key] for key in (
        'appearance_seed', 'materials_sha256', 'material_profile_version')}
    source.write_text(json.dumps(value))
    return source, parent, quality


def build(source, parent, quality, output, encoder=encode):
    def load(path, **kwargs): return json.loads(Path(path).read_text())
    with patch.object(material, '_load_material_manifest', side_effect=load), \
         patch('drone_nav.dagger_data.validate_dagger_manifest', side_effect=load), \
         patch.dict('drone_nav.dagger_data.ARRAY_SPECS', {key: (None, ()) for key in json.loads(source.read_text())['episodes'][0]['hashes']}, clear=True):
        return material.build_material_feature_cache(source, output, encoder,
            parent_checkpoint=parent, expected_parent_sha256=sha256(parent), encoder_sha256=ENCODER,
            teacher_quality_report=quality, expected_source_manifest_sha256=sha256(source),
            teacher_quality_report_sha256=sha256(quality), device='test', _test_mode=True)


def validate(path):
    with patch.object(material, '_load_material_manifest', side_effect=lambda p, **kw: json.loads(Path(p).read_text())):
        return material.validate_material_feature_cache(path)


def canonical_view(path):
    with patch.object(material, '_load_material_manifest', side_effect=lambda p, **kw: json.loads(Path(p).read_text())):
        return material.validated_appearance_manifest(path)


def test_new_rgb_is_encoded_and_live_parity_palette_encoder_provenance_bound(tmp_path):
    source, parent, quality = material_source(tmp_path / 'raw')
    calls = []
    def observed(frames):
        calls.append(frames.copy())
        return encode(frames)
    path = build(source, parent, quality, tmp_path / 'cache', observed)
    sidecar = validate(path)
    base_path = Path(sidecar['base_cache_ref']['path'])
    base = json.loads(base_path.read_text())
    raw = json.loads(source.read_text())
    pixels = np.load(source.parent / raw['episodes'][0]['frames'])
    features = np.load(base_path.parent / base['episodes'][0]['features'])
    np.testing.assert_array_equal(calls[0], pixels)
    np.testing.assert_array_equal(features, encode(pixels))
    assert len(calls) >= 3 and all(len(batch) == 1 for batch in calls[1:])
    assert base['source_environment_metadata']['appearance_version'] == PROFILE_VERSION
    assert sidecar['material_provenance']['episodes'][0]['rgb_array_sha256'] == raw['episodes'][0]['hashes']['frames']
    assert sidecar['material_provenance']['episodes'][0]['materials_sha256'] == raw['episodes'][0]['materials_sha256']
    assert sidecar['encoder_sha256'] == ENCODER
    parity = json.loads(Path(sidecar['parity_report_ref']['path']).read_text())
    assert parity['accepted'] and parity['max_abs_error'] == 0
    assert parity['raw_source_ref']['sha256'] == sha256(source)
    assert parity['base_cache_ref']['sha256'] == sha256(base_path)


def test_compatibility_view_is_only_in_memory_and_retains_actual_environment(tmp_path):
    source, parent, quality = material_source(tmp_path / 'raw')
    path = build(source, parent, quality, tmp_path / 'cache')
    sidecar = validate(path)
    base_path = Path(sidecar['base_cache_ref']['path'])
    before = base_path.read_bytes()
    view = canonical_view(path)
    assert view['source_environment_metadata'] == planner_settings('diverse20-v1')
    assert view['actual_source_environment_metadata']['appearance_version'] == PROFILE_VERSION
    assert view['source_contract_hash'] != view['actual_source_contract_hash']
    assert view['appearance_compatibility']['allowed_metadata_differences'] == [{
        'field': 'appearance_version', 'original': planner_settings('diverse20-v1')['appearance_version'], 'actual': PROFILE_VERSION}]
    assert base_path.read_bytes() == before
    with pytest.raises(ValueError, match='sidecar'):
        material.validated_appearance_manifest(base_path)


@pytest.mark.parametrize('field,value', [('physics_hz', 120), ('fov_degrees', 80), ('state_dim', 14),
                                       ('tracker_hz', 40), ('jpeg_quality', 95), ('appearance_version', 'unknown')])
def test_unexpected_physics_camera_state_action_or_profile_changes_rejected_before_encode(tmp_path, field, value):
    source, parent, quality = material_source(tmp_path / 'raw')
    raw = json.loads(source.read_text())
    raw['collection']['environment_metadata'][field] = value
    source.write_text(json.dumps(raw))
    with pytest.raises(ValueError, match='appearance_version|only appearance_version'):
        build(source, parent, quality, tmp_path / 'cache', lambda _: pytest.fail('encoded incompatible data'))


def test_palette_mismatch_rejected_and_failed_live_parity_not_published(tmp_path):
    source, parent, quality = material_source(tmp_path / 'raw')
    raw = json.loads(source.read_text())
    raw['episodes'][0]['material_assignment']['ground_rgba'][0] += .01
    source.write_text(json.dumps(raw))
    with pytest.raises(ValueError, match='assignment/profile/palette'):
        build(source, parent, quality, tmp_path / 'palette-bad')
    source2, parent, quality = material_source(tmp_path / 'raw2', seed=840001, appearance_seed=2100001)
    def wrong_live(frames):
        features = encode(frames)
        if len(frames) == 1:
            features += 1
        return features
    with pytest.raises(ValueError, match='cached/live actual-RGB'):
        build(source2, parent, quality, tmp_path / 'parity-bad', wrong_live)
    assert not (tmp_path / 'parity-bad/appearance-cache.json').exists()
    report = json.loads((tmp_path / 'parity-bad/appearance-feature-parity.json').read_text())
    assert not report['accepted'] and report['max_abs_error'] == 1


def test_sidecar_source_palette_rgb_and_encoder_tampering_rejected(tmp_path):
    source, parent, quality = material_source(tmp_path / 'raw')
    path = build(source, parent, quality, tmp_path / 'cache')
    original = json.loads(path.read_text())
    for field in ('encoder_sha256', 'base_cache_implementation_sha256'):
        changed = deepcopy(original); changed[field] = '0' * 64
        path.write_text(json.dumps(changed))
        with pytest.raises(ValueError): validate(path)
    changed = deepcopy(original)
    changed['material_provenance']['episodes'][0]['rgb_array_sha256'] = '0' * 64
    path.write_text(json.dumps(changed))
    with pytest.raises(ValueError, match='profile/RGB/source'): validate(path)
    path.write_text(json.dumps(original))
    source.write_text(source.read_text() + '\n')
    with pytest.raises(ValueError, match='SHA256'): validate(path)


def test_cross_split_geometry_and_appearance_seeds_remain_disjoint(tmp_path):
    source, parent, quality = material_source(tmp_path / 'train', appearance_seed=2100000)
    train = build(source, parent, quality, tmp_path / 'train-cache')
    source2, parent, quality = material_source(tmp_path / 'val', split='validation', seed=940000, appearance_seed=3100000)
    val = build(source2, parent, quality, tmp_path / 'val-cache')
    with patch.object(material, '_load_material_manifest', side_effect=lambda p, **kw: json.loads(Path(p).read_text())):
        tr, va, proof = material.validate_appearance_cache_splits(train, val)
    assert tr[0]['split'] == 'train' and va[0]['split'] == 'validation'
    assert proof['canonical_environment_metadata'] == planner_settings('diverse20-v1')
    source3, parent, quality = material_source(tmp_path / 'overlap', split='validation', seed=940001, appearance_seed=2100000)
    overlap = build(source3, parent, quality, tmp_path / 'overlap-cache')
    with patch.object(material, '_load_material_manifest', side_effect=lambda p, **kw: json.loads(Path(p).read_text())):
        with pytest.raises(ValueError, match='appearance seed'):
            material.validate_appearance_cache_splits(train, overlap)


def test_changed_pixels_get_new_features_and_cannot_relabel_existing_cache(tmp_path):
    source, parent, quality = material_source(tmp_path / 'raw')
    first = build(source, parent, quality, tmp_path / 'first')
    sidecar = validate(first)
    base_path = Path(sidecar['base_cache_ref']['path'])
    base = json.loads(base_path.read_text())
    original = np.load(base_path.parent / base['episodes'][0]['features']).copy()
    raw = json.loads(source.read_text())
    rgb_path = source.parent / raw['episodes'][0]['frames']
    pixels = np.load(rgb_path)
    pixels += 20
    np.save(rgb_path, pixels)
    raw['episodes'][0]['hashes']['frames'] = sha256(rgb_path)
    source.write_text(json.dumps(raw))
    with pytest.raises(ValueError, match='SHA256'):
        build(source, parent, quality, tmp_path / 'first')
    second = build(source, parent, quality, tmp_path / 'second')
    second_base_path = Path(validate(second)['base_cache_ref']['path'])
    second_base = json.loads(second_base_path.read_text())
    changed = np.load(second_base_path.parent / second_base['episodes'][0]['features'])
    np.testing.assert_array_equal(changed, encode(pixels))
    np.testing.assert_array_equal(changed - original, 20)


def test_old_anchor_and_new_appearance_mix_only_through_audited_comparison_views(tmp_path):
    source, parent, quality = material_source(tmp_path / 'raw')
    new_train = build(source, parent, quality, tmp_path / 'new-train')
    with patch('test_recovery_features.ENVIRONMENT', planner_settings('diverse20-v1')):
        old_train = anchor(tmp_path / 'old', parent)
    source2, parent, quality = material_source(tmp_path / 'val', split='validation', seed=940000, appearance_seed=3100000)
    new_val = build(source2, parent, quality, tmp_path / 'new-val')
    before = Path(old_train).read_bytes()
    with patch.object(material, '_load_material_manifest', side_effect=lambda p, **kw: json.loads(Path(p).read_text())):
        train, val, report = material.validate_appearance_cache_splits([old_train, new_train], [new_val])
    assert [m['source_name'] for m in train] == ['anchor', 'dagger']
    assert train[0]['appearance_compatibility']['sidecar_ref'] is None
    assert train[1]['appearance_compatibility']['sidecar_ref']['path'] == str(new_train)
    assert train[0]['source_environment_metadata'] == train[1]['source_environment_metadata'] == val[0]['source_environment_metadata']
    assert train[1]['actual_source_environment_metadata'] != train[0]['actual_source_environment_metadata']
    assert len(report['cache_comparisons']) == 3
    assert Path(old_train).read_bytes() == before


def test_unmocked_material_writer_validator_to_actual_rgb_feature_sidecar(tmp_path):
    """Use all15 real arrays/source snapshots; only simulator/actor/encoder are tiny."""
    from drone_nav import material_collection
    from drone_nav.dagger_data import file_hash
    class Actor:
        def reset(self): pass
        def predict(self, frame, state, previous_action9):
            return np.tile([.2, 0., 0.], (3, 1)).astype(np.float32)
    class Teacher:
        def __init__(self, scene, clearance=.35): pass
        def waypoints(self, position):
            return np.zeros((3, 3), np.float32), {'valid': True, 'reason': 'test_route'}
    class Env:
        def __init__(self, *, appearance_seed, max_steps, **kwargs):
            self.materials = material_assignment(appearance_seed)
            self.materials_sha256 = _canonical(self.materials)
            self.limit, self.steps = max_steps, 0
            self.scene, self.raw = object(), np.zeros(16, np.float64)
        def __enter__(self): return self
        def __exit__(self, *args): pass
        def observation(self):
            image = np.empty((224, 224, 3), np.uint8)
            image[:] = np.asarray(self.materials['ground_rgba'][:3]) * 255
            state = np.zeros(13, np.float32); state[:3] = [2 - self.raw[0], 0, 0]; state[12] = 1.
            return {'planner_due': self.steps % 8 == 0, 'timestamp': self.steps / 80., 'frame': image, 'state': state}
        def reset(self, seed): return self.observation()
        def step(self, action):
            self.raw[0] += float(action[0]) / 80
            self.steps += 1
            return self.observation(), 0., False, self.steps >= self.limit, {
                'success': False, 'material_profile_version': PROFILE_VERSION, 'materials_sha256': self.materials_sha256}
    parent = tmp_path / 'parent.pt'; parent.write_bytes(b'unit test policy')
    reservations = tmp_path / 'reservations.json'; reservations.write_text('[]')
    plan = material_collection.pilot_plan('train', [])
    source_path = material_collection.collect_material_dataset(tmp_path / 'actual-raw', plan, parent,
        expected_parent_sha256=file_hash(parent), split='train', reservations_path=reservations,
        _test_mode=True, _actor_factory=Actor, _env_factory=Env, _teacher_factory=Teacher, _max_test_steps=9)
    raw = material_collection.validate_material_manifest(source_path, check_hashes=True)
    assert len(raw['episodes']) == 40 and raw['n'] == 80 and raw['production_eligible'] is False
    quality = tmp_path / 'quality.json'
    quality.write_text(json.dumps({'schema_version': 'recovery-teacher-quality-v1', 'status': 'complete',
        'teacher_contract': raw['teacher_contract'], 'teacher_source_sha256': raw['source_hashes']['recovery_teacher.py'],
        'gate': {'accepted': True}}))
    sidecar_path = material.build_material_feature_cache(source_path, tmp_path / 'actual-cache', encode,
        parent_checkpoint=parent, expected_parent_sha256=sha256(parent), encoder_sha256=ENCODER,
        teacher_quality_report=quality, expected_source_manifest_sha256=sha256(source_path),
        teacher_quality_report_sha256=sha256(quality), device='test', _test_mode=True)
    sidecar = material.validate_material_feature_cache(sidecar_path, check_hashes=True)
    assert sidecar['status'] == 'complete'
    assert len(sidecar['material_provenance']['episodes']) == 40
    base_path = Path(sidecar['base_cache_ref']['path'])
    cache = json.loads(base_path.read_text())
    for observed, cached in zip(raw['episodes'], cache['episodes']):
        pixels = np.load(source_path.parent / observed['frames'])[:observed['n']]
        features = np.load(base_path.parent / cached['features'])
        np.testing.assert_array_equal(features, encode(pixels))
    comparison = material.validated_appearance_manifest(sidecar_path)
    assert comparison['source_environment_metadata'] == planner_settings('diverse20-v1')
    assert comparison['actual_source_environment_metadata']['appearance_version'] == PROFILE_VERSION
