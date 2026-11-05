"""Causal cache/resume, anchor compatibility and balanced recovery windows."""
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest

from drone_nav.recovery_features import (FEATURE_DIM, RecoverySequenceDataset, build_recovery_feature_cache,
    register_anchor_cache, endpoint_focus_mask, estimate_recovery_cache_bytes, validate_recovery_cache,
    validate_recovery_cache_splits, sha256, _canonical)

ENVIRONMENT = {'camera_hz': 10, 'tracker_hz': 80, 'scene_suite': 'diverse20-v1'}
ENCODER = 'a' * 64
TEACHER_SHA = 'b' * 64


def parent_and_quality(root):
    parent = root / 'parent.pt'
    if not parent.exists():
        parent.write_bytes(b'frozen original encoder parent')
    quality = root / 'quality.json'
    quality.write_text(json.dumps({'schema_version': 'recovery-teacher-quality-v1', 'status': 'complete',
        'teacher_contract': 'teacher-v1', 'teacher_source_sha256': TEACHER_SHA, 'gate': {'accepted': True}}))
    return parent, quality


def raw_source(root, *, split='train', lengths=(80, 5), base_seed=800000, modes=None, groups=None):
    root.mkdir()
    parent, quality = parent_and_quality(root.parent)
    modes = modes or ['student'] * len(lengths)
    episodes = []
    for index, n in enumerate(lengths):
        mode = modes[index]
        seed = base_seed + index if groups is None else groups[index]
        episode = dict(episode_id=f'e{index}', scene_id=f'family:{seed}', scene_group_id=f'family:{seed}',
            seed=seed, n=n, mode=mode, teacher_start_row=3 if mode == 'expert_recovery' else None,
            outcome={'success': False}, stall_rows=[], hashes={})
        counts = np.full(n, 8, np.uint8)
        commands = np.zeros((n, 8, 4), np.float32)
        commands[:, :, 0] = np.arange(n)[:, None] / 1000.
        mask = np.ones(n, np.bool_)
        if mode == 'expert_recovery':
            mask[:3] = False
        if n > 10:
            mask[1] = False
        arrays = dict(frames=np.full((n, 2, 2, 3), 90 + index, np.uint8),
            states=np.repeat(np.arange(n, dtype=np.float32)[:, None], 13, axis=1),
            targets=np.zeros((n, 3, 3), np.float32), timestamps=np.arange(n, dtype=np.float64) / 10,
            executed_commands=commands, action_counts=counts, endpoint_masks=mask)
        for key, values in arrays.items():
            path = root / f'{index}-{key}.npy'; np.save(path, values)
            episode[key], episode['hashes'][key] = path.name, sha256(path)
        episodes.append(episode)
    manifest = root / 'manifest.json'
    manifest.write_text(json.dumps({'split': split, 'episodes': episodes, 'teacher_contract': 'teacher-v1',
        'source_hashes': {'recovery_teacher.py': TEACHER_SHA}, 'parent_checkpoint_sha256': 'c' * 64,
        'teacher_quality_report_sha256': sha256(quality),
        'collection': {'environment_metadata': ENVIRONMENT, 'reserved_scene_seeds': []}}))
    return manifest, parent, quality


def encode(frames):
    return np.repeat(frames[:, 0, 0, :1].astype(np.float32), FEATURE_DIM, axis=1)


def build(source, parent, quality, output, encoder=encode, **kwargs):
    with patch('drone_nav.dagger_data.validate_dagger_manifest', side_effect=lambda p, **kw: json.loads(Path(p).read_text())), \
         patch.dict('drone_nav.dagger_data.ARRAY_SPECS', {key: (None, ()) for key in json.loads(source.read_text())['episodes'][0]['hashes']}, clear=True):
        return build_recovery_feature_cache(source, output, encoder, parent_checkpoint=parent,
            expected_parent_sha256=sha256(parent), encoder_sha256=ENCODER, teacher_quality_report=quality,
            device='test', _test_mode=True, **kwargs)


def anchor(root, parent, *, split='train', seed=100000, n=4):
    from drone_nav.temporal_data import CACHE_SCHEMA, encoder_implementation_sha256
    root.mkdir()
    raw, audit = root / 'raw.json', root / 'audit.json'
    raw.write_text(json.dumps({'split': split, 'episodes': []})); audit.write_text('{}')
    arrays = dict(features=np.ones((n, FEATURE_DIM), np.float32), states=np.zeros((n, 13), np.float32),
                  targets=np.zeros((n, 3, 3), np.float32), timestamps=np.arange(n, dtype=np.float64) / 10,
                  mask=np.ones(n, np.bool_))
    episode = dict(scene_id=f'old:{seed}', seed=seed, n=n, included_count=n, hashes={})
    for key, values in arrays.items():
        path = root / (key + '.npy'); np.save(path, values)
        episode[key], episode['hashes'][key] = path.name, sha256(path)
    path = root / 'manifest.json'
    path.write_text(json.dumps(dict(schema_version=CACHE_SCHEMA, feature_dim=FEATURE_DIM, feature_dtype='float32',
        context_length=16, sample_hz=10, state_dim=13, split=split, status='complete',
        source_name='original_' + split, source_manifest=str(raw), source_manifest_sha256=sha256(raw),
        audit_path=str(audit), audit_sha256=sha256(audit), parent_checkpoint_sha256=sha256(parent), encoder_sha256=ENCODER,
        encode_implementation_sha256=encoder_implementation_sha256(), source_environment_metadata=ENVIRONMENT,
        source_contract_hash=_canonical(ENVIRONMENT), episodes=[episode], n=n, included_count=n)))
    return register_anchor_cache(path, root.parent / (root.name + '-wrapped'), parent_checkpoint=parent,
        expected_parent_sha256=sha256(parent), encoder_sha256=ENCODER, expected_source_manifest_sha256=sha256(raw))


def test_context_independent_cache_causal_actions_suffix_and_uncompacted_history(tmp_path):
    source, parent, quality = raw_source(tmp_path / 'raw', modes=['expert_recovery', 'student'])
    path = build(source, parent, quality, tmp_path / 'cache')
    manifest = validate_recovery_cache(path)
    assert 'context_length' not in manifest
    assert manifest['behavior_checkpoint_sha256'] != manifest['parent_checkpoint_sha256']
    for context in (64, 128):
        data = RecoverySequenceDataset(path, context_length=context, resident=True, max_ram_gib=.1)
        assert data.resident_bytes == estimate_recovery_cache_bytes(path)
        features, states, actions, lengths, targets = data.batch([0, 70, 77])
        assert lengths[0] == 4 and states[0, :4, 0].tolist() == [0, 1, 2, 3]
        assert actions[0, 0].tolist() == [0] * 9
        assert actions[0, 3, 0] == pytest.approx(.002)  # Executed row2, never current row3.
        assert actions[0, 3, 8] == 1
        assert states[1, lengths[1] - 1, 0] == 73
        assert states[2, 0, 0] == 0  # First row of distinct second episode.
        assert np.all(features[0, 4:] == 0) and np.all(actions[0, 4:] == 0)
        assert data.source_labels([0, 77]) == ['dagger', 'dagger']
        assert set(data.episodes[0]['focus_endpoint_indices']) == set(data.episodes[0]['endpoint_indices'])
    with pytest.raises(ValueError, match='64 or 128'):
        RecoverySequenceDataset(path, context_length=16)


def test_anchor_reuse_checks_hashes_and_uses_unavailable_zero_actions(tmp_path):
    parent, _ = parent_and_quality(tmp_path)
    path = anchor(tmp_path / 'legacy', parent)
    data = RecoverySequenceDataset(path, context_length=64)
    assert np.all(data.batch([0, 3])[2] == 0)
    assert data.source_labels([0]) == ['anchor']
    legacy = json.loads((tmp_path / 'legacy/manifest.json').read_text())
    assert Path(json.loads(path.read_text())['episodes'][0]['features']).is_absolute()
    (tmp_path / 'legacy/raw.json').write_text('tampered')
    with pytest.raises(ValueError, match='reference SHA256'):
        validate_recovery_cache(path)


def test_source_and_episode_balanced_focus_sampling_does_not_weight_long_stalls(tmp_path):
    raw, parent, quality = raw_source(tmp_path / 'raw', lengths=(100, 10))
    dagger = build(raw, parent, quality, tmp_path / 'cache')
    old = anchor(tmp_path / 'legacy', parent)
    data = RecoverySequenceDataset([old, dagger], context_length=128)
    order = data.epoch_order(11, num_samples=120, source_weights={'anchor': .5, 'dagger': .5})
    np.testing.assert_array_equal(order, data.epoch_order(11, num_samples=120, source_weights={'anchor': .5, 'dagger': .5}))
    ep = data.endpoints[order, 0]
    np.testing.assert_array_equal(np.bincount(ep), [60, 30, 30])
    first_dagger = order[ep == 1]
    assert np.isin(first_dagger, data.episodes[1]['focus_endpoint_indices']).sum() == 15
    assert len(data) > 100
    with pytest.raises(ValueError, match='source weights'):
        data.epoch_order(1, source_weights={'dagger': 1})


def test_bounded_resume_does_not_reencode_and_rejects_partial_tampering(tmp_path):
    raw, parent, quality = raw_source(tmp_path / 'raw', lengths=(5,))
    clock, calls = [0.], []
    def encoder(frames):
        calls.append(len(frames)); clock[0] += 2
        return encode(frames)
    with patch('drone_nav.recovery_features.time.monotonic', side_effect=lambda: clock[0]):
        path = build(raw, parent, quality, tmp_path / 'cache', encoder, batch_size=2, max_seconds=1)
    assert json.loads(path.read_text())['status'] == 'building' and calls == [2]
    path = build(raw, parent, quality, tmp_path / 'cache', encoder, batch_size=2)
    assert calls == [2, 2, 1]
    build(raw, parent, quality, tmp_path / 'cache', lambda _: pytest.fail('reencoded'))
    with patch('drone_nav.recovery_features.time.monotonic', side_effect=lambda: clock[0]):
        build(raw, parent, quality, tmp_path / 'tamper', encoder, batch_size=2, max_seconds=1)
    array = np.load(tmp_path / 'tamper/episodes/00000/features.partial.npy', mmap_mode='r+')
    array[0, 0] += 1; array.flush()
    with pytest.raises(ValueError, match='partial feature SHA256'):
        build(raw, parent, quality, tmp_path / 'tamper', batch_size=2)


def test_split_groups_repeated_train_seeds_protected_seeds_and_quality_gate(tmp_path):
    raw, parent, quality = raw_source(tmp_path / 'train', lengths=(5, 5), groups=[800000, 800000])
    train = build(raw, parent, quality, tmp_path / 'train-cache')
    rawval, _, _ = raw_source(tmp_path / 'val', split='validation', lengths=(5,), base_seed=900000)
    val = build(rawval, parent, quality, tmp_path / 'val-cache')
    assert validate_recovery_cache_splits(train, val)[0][0]['split'] == 'train'
    rawbad, _, _ = raw_source(tmp_path / 'bad', split='validation', lengths=(5,), base_seed=800000)
    bad = build(rawbad, parent, quality, tmp_path / 'bad-cache')
    with pytest.raises(ValueError, match='overlap'):
        validate_recovery_cache_splits(train, bad)
    blocked, _, _ = raw_source(tmp_path / 'blocked', lengths=(5,), base_seed=700119)
    with pytest.raises(ValueError, match='reservations'):
        build(blocked, parent, quality, tmp_path / 'blocked-cache')
    gate = json.loads(quality.read_text()); gate['gate']['accepted'] = False
    quality.write_text(json.dumps(gate))
    with pytest.raises(ValueError, match='accepted'):
        build(raw, parent, quality, tmp_path / 'rejected')


def test_real_action_model_forward_from_dataset_and_memory_budget(tmp_path):
    torch = pytest.importorskip('torch')
    from test_temporal_model import FakeParent
    from drone_nav.action_temporal_model import ActionTemporalWaypointPlanner
    raw, parent, quality = raw_source(tmp_path / 'raw', lengths=(5,))
    path = build(raw, parent, quality, tmp_path / 'cache')
    with pytest.raises(ValueError, match='explicit positive'):
        RecoverySequenceDataset(path, resident=True)
    with pytest.raises(MemoryError):
        RecoverySequenceDataset(path, resident=True, max_ram_gib=1e-10)
    values = RecoverySequenceDataset(path, context_length=128).batch([0, 4])
    old_threads = torch.get_num_threads(); torch.set_num_threads(1)
    try:
        fake_parent = FakeParent()
        model = ActionTemporalWaypointPlanner(context_length=128, parent=fake_parent)
        model.load_parent({'model_contract': 'mobilenetv3large224-state13-world-waypoints3-v1',
                           'model': fake_parent.state_dict()}, checkpoint_sha256='d' * 64)
        output = model(*(torch.from_numpy(a) for a in values[:4]))
        assert output.shape == (2, 3, 3) and torch.isfinite(output).all()
    finally:
        torch.set_num_threads(old_threads)


def test_failure_and_stall_focus_is_bounded_and_does_not_consume_background():
    mask = np.ones(300, np.bool_)
    episode = dict(n=300, mode='student', outcome={'success': False}, stall_rows=list(range(80, 300)))
    focus = endpoint_focus_mask(episode, mask)
    assert focus.sum() == 61  # Last40 plus one21-row backward stall window.
    assert np.all(focus[60:81]) and np.all(focus[260:]) and not focus[81:260].any()


def test_cached_future_commands_and_suffix_mask_tampering_are_rejected(tmp_path):
    raw, parent, quality = raw_source(tmp_path / 'raw', lengths=(8,), modes=['expert_recovery'])
    path = build(raw, parent, quality, tmp_path / 'cache')
    manifest = json.loads(path.read_text())
    ep = manifest['episodes'][0]
    actions_path = path.parent / ep['actions']
    actions = np.load(actions_path); actions[3, 0] = .123
    np.save(actions_path, actions)
    ep['hashes']['actions'] = sha256(actions_path); path.write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match='previous executed'):
        validate_recovery_cache(path)


def test_gate002_cache_preserves_and_verifies_rejected001_reference(tmp_path):
    raw, parent, quality = raw_source(tmp_path / 'raw', lengths=(5,))
    rejected = tmp_path / 'quality-001.json'
    rejected.write_text(json.dumps({'gate': {'accepted': False}}))
    report = json.loads(quality.read_text())
    report.update(gate_profile='bounded-safe-prefix-recovery-plus-unsafe-rejection-v1',
                  prior_report={'path': str(rejected), 'sha256': sha256(rejected),
                                'gate_accepted': False, 'preserved_unchanged': True})
    quality.write_text(json.dumps(report))
    source = json.loads(raw.read_text()); source['teacher_quality_report_sha256'] = sha256(quality)
    raw.write_text(json.dumps(source))
    path = build(raw, parent, quality, tmp_path / 'cache')
    manifest = validate_recovery_cache(path)
    assert manifest['teacher_quality_report_ref']['prior_rejected_report_ref']['sha256'] == sha256(rejected)
    rejected.write_text(json.dumps({'gate': {'accepted': True}}))
    with pytest.raises(ValueError, match='reference SHA256'):
        validate_recovery_cache(path)
