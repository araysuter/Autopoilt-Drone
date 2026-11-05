"""Reference-only action retention, strict train proofs and unchanged epoch budget."""
import json
from pathlib import Path

import numpy as np
import pytest

from drone_nav.retention_features import (RetentionSequenceDataset, build_retention_view,
    validate_retention_view, validate_retention_training_splits, estimate_retention_cache_bytes)
from drone_nav.recovery_features import estimate_recovery_cache_bytes, validate_recovery_cache, sha256
from test_recovery_features import raw_source, build, anchor


@pytest.fixture(autouse=True)
def isolated_raw_validation(monkeypatch):
    # Small synthetic RGB fixtures; real raw validation is covered independently.
    monkeypatch.setattr('drone_nav.dagger_data.validate_dagger_manifest',
                        lambda p, **kwargs: json.loads(Path(p).read_text()))


def make_retention_source(root, *, split='train', base_seed=800000, noise=0., wrong_actor=False,
                          successful=(0, 1), mode='student'):
    raw, parent, quality = raw_source(root, split=split, base_seed=base_seed, lengths=(12, 6, 4))
    value = json.loads(raw.read_text())
    actor = 'c' * 64 if wrong_actor else sha256(parent)
    value['parent_checkpoint_sha256'] = actor
    value['collection'].update(parent_checkpoint=str(parent), parent_checkpoint_sha256=actor,
        control_noise_mps_std=noise, actor_settings={'model_contract': 'mobilenetv3large224-state13-world-waypoints3-v1',
                                                    'device': 'mps', 'mps_fallback': False})
    for index, ep in enumerate(value['episodes']):
        ep['family'] = f'family-{index}'
        ep['mode'] = mode
        ep['outcome'] = {'success': index in successful, 'collision': index not in successful,
                         'out_of_bounds': False, 'altitude_violation': False}
        for key, data in (('behavior_actor', np.zeros(ep['n'], np.uint8)),
                          ('expert_valid', np.load(raw.parent / ep['endpoint_masks']))):
            path = raw.parent / f'{index}-{key}.npy'; np.save(path, data)
            ep[key], ep['hashes'][key] = path.name, sha256(path)
    raw.write_text(json.dumps(value))
    cache = build(raw, parent, quality, root.parent / (root.name + '-cache'))
    return raw, cache, parent, quality


def make_view(cache, raw, parent, path, **kwargs):
    return build_retention_view(cache, path, expected_cache_sha256=sha256(cache),
        expected_raw_manifest_sha256=sha256(raw), expected_behavior_checkpoint_sha256=sha256(parent), **kwargs)


def test_descriptor_retains_all_success_rows_and_never_launders_teacher_mask(tmp_path):
    raw, cache, parent, _ = make_retention_source(tmp_path / 'source')
    before = {p: sha256(p) for p in (raw, cache, parent)}
    before_files = set(tmp_path.rglob('*'))
    path = make_view(cache, raw, parent, tmp_path / 'retention-v1.json', expected_selected_episodes=2,
                     expected_rows=18, required_families=['family-0', 'family-1'])
    value = validate_retention_view(path)
    assert set(tmp_path.rglob('*')) - before_files == {path}
    assert value['no_array_payloads'] is True and value['source_name'] == 'retention'
    assert value['n'] == value['included_count'] == 18
    assert value['source_teacher_endpoint_count'] == 17
    assert value['teacher_invalid_parent_target_rows'] == 1
    assert [ep['source_episode_index'] for ep in value['episodes']] == [0, 1]
    assert value['episodes'][0]['retention_mask']['sha256'] == __import__('hashlib').sha256(np.ones(12, np.bool_).tobytes()).hexdigest()
    assert np.load(value['episodes'][0]['source_endpoint_mask_ref']['path'])[1] == 0
    assert {p: sha256(p) for p in before} == before
    assert value['teacher_labels_not_supervision'] and value['source_DAgger_masks_unchanged']


@pytest.mark.parametrize('context', [64, 128])
def test_dataset_aliases_payload_keeps_real_actions_and_full_teacher_invalid_history(tmp_path, context):
    raw, cache, parent, _ = make_retention_source(tmp_path / 'source')
    old = anchor(tmp_path / 'legacy', parent)
    view = make_view(cache, raw, parent, tmp_path / 'view.json')
    dataset = RetentionSequenceDataset([old, cache], retention_view_paths=[view], split='train',
        context_length=context, resident=True, max_ram_gib=.1)
    retention = next(i for i, ep in enumerate(dataset.episodes) if ep['source_name'] == 'retention')
    ep = dataset.episodes[retention]; original = ep['retention_source_episode_index']
    assert dataset._arrays[retention] is dataset._arrays[original]
    assert dataset._arrays[original]['mask'][1] == 0
    assert not ((dataset.endpoints[:dataset.base_epoch_samples] == [original, 1]).all(axis=1)).any()
    index = int(ep['endpoint_indices'][3])
    features, states, actions, lengths, targets = dataset.batch([index])
    assert lengths.tolist() == [4]
    assert states[0, :4, 0].tolist() == [0, 1, 2, 3]  # Teacher-invalid row1 is history.
    assert actions[0, 3, 0] == pytest.approx(.002)  # Previous executed row2, not row3.
    assert actions[0, 3, 8] == 1 and actions[0, 0, 8] == 0
    assert np.all(actions[0, 4:] == 0)
    assert dataset.source_labels([index]) == ['retention']
    assert dataset.retention_overlap_report['rows_also_dagger_valid'] == 17
    assert dataset.retention_overlap_report['rows_dagger_invalid'] == 1
    assert dataset.retention_overlap_report['feature_action_payload_bytes_copied'] == 0
    assert dataset.resident_bytes == estimate_retention_cache_bytes([old, cache], [view])
    assert dataset.resident_bytes == estimate_recovery_cache_bytes([old, cache]) + 18 * 32


def test_fixed_base_epoch_count_and_exact_three_source_episode_quotas(tmp_path):
    raw, cache, parent, _ = make_retention_source(tmp_path / 'source')
    old = anchor(tmp_path / 'legacy', parent)
    view = make_view(cache, raw, parent, tmp_path / 'view.json')
    dataset = RetentionSequenceDataset([old, cache], retention_view_paths=view, context_length=128)
    assert dataset.base_epoch_samples == dataset.epoch_samples == 25  #4anchor+21teacher-valid DAgger.
    assert len(dataset) == 43
    weights = {'anchor': .25, 'retention': .25, 'dagger': .5}
    assert len(dataset.epoch_order(7, source_weights=weights)) == 25
    order = dataset.epoch_order(7, num_samples=80, source_weights=weights)
    np.testing.assert_array_equal(order, dataset.epoch_order(7, num_samples=80, source_weights=weights))
    labels = dataset.source_labels(order)
    assert {label: labels.count(label) for label in weights} == {'anchor': 20, 'retention': 20, 'dagger': 40}
    counts = np.bincount(dataset.endpoints[order, 0], minlength=len(dataset.episodes))
    retention_counts = [counts[i] for i, ep in enumerate(dataset.episodes) if ep['source_name'] == 'retention']
    assert retention_counts == [10, 10]  # Different episode lengths do not change quotas.
    assert dataset.retention_overlap_report['addressable_dataset_samples'] == 43


@pytest.mark.parametrize('condition,message', [('noise', 'noiseless'), ('actor', 'original parent'),
                                                ('mode', 'only student'), ('val', 'TRAIN')])
def test_wrong_behavior_noise_teacher_takeover_and_validation_sources_rejected(tmp_path, condition, message):
    kwargs = {'noise': .01} if condition == 'noise' else {'wrong_actor': True} if condition == 'actor' else {'mode': 'expert'} if condition == 'mode' else {'split': 'validation', 'base_seed': 900000}
    raw, cache, parent, _ = make_retention_source(tmp_path / 'source', **kwargs)
    with pytest.raises(ValueError, match=message):
        make_view(cache, raw, parent, tmp_path / 'view.json')
    assert not (tmp_path / 'view.json').exists()


@pytest.mark.parametrize('changed', ['virtual_mask', 'original_mask', 'failed_episode', 'selection_count', 'array_hash'])
def test_view_tampering_cannot_change_selection_masks_or_success_proofs(tmp_path, changed):
    raw, cache, parent, _ = make_retention_source(tmp_path / 'source')
    path = make_view(cache, raw, parent, tmp_path / 'view.json')
    value = json.loads(path.read_text())
    if changed == 'virtual_mask':value['episodes'][0]['retention_mask']['sha256'] = '0' * 64
    elif changed == 'original_mask':value['episodes'][0]['source_endpoint_mask_ref']['sha256'] = '0' * 64
    elif changed == 'failed_episode':value['episodes'][0]['source_episode_index'] = 2
    elif changed == 'selection_count':value['selection_audit']['selected_episodes'] += 1
    else:value['episodes'][0]['source_array_sha256']['actions'] = '0' * 64
    path.write_text(json.dumps(value))
    with pytest.raises(ValueError, match='selection/mask/provenance'):
        validate_retention_view(path)


def test_split_guard_requires_same_train_artifact_and_no_duplicate_views(tmp_path):
    raw, cache, parent, _ = make_retention_source(tmp_path / 'source')
    train_anchor = anchor(tmp_path / 'anchor-train', parent)
    view = make_view(cache, raw, parent, tmp_path / 'view.json')
    rv, val, _, _ = make_retention_source(tmp_path / 'val', split='validation', base_seed=900000)
    val_anchor = anchor(tmp_path / 'anchor-val', parent, split='validation', seed=200000)
    a, b, views = validate_retention_training_splits([train_anchor, cache], [val_anchor, val], [view])
    assert len(views) == 1 and views[0]['source_name'] == 'retention'
    with pytest.raises(ValueError, match='exact cache already in TRAIN'):
        RetentionSequenceDataset([train_anchor], retention_view_paths=[view])
    with pytest.raises(ValueError, match='TRAIN-only'):
        RetentionSequenceDataset([val_anchor, val, cache], split='validation', retention_view_paths=[view])
    with pytest.raises(ValueError, match='duplicate retention'):
        RetentionSequenceDataset([train_anchor, cache], retention_view_paths=[view, view])
    # The overlap exception applies only across objectives for the SAME train
    # artifact. It never weakens the ordinary train/validation group guard.
    rb, overlap, _, _ = make_retention_source(tmp_path / 'overlap', split='validation', base_seed=800000)
    with pytest.raises(ValueError, match='overlap crosses splits'):
        validate_retention_training_splits([train_anchor, cache], [val_anchor, overlap], [view])


def test_no_overwrite_selection_expectations_and_source_tampering(tmp_path):
    raw, cache, parent, _ = make_retention_source(tmp_path / 'source')
    with pytest.raises(ValueError, match='row count'):
        make_view(cache, raw, parent, tmp_path / 'wrong.json', expected_rows=17)
    path = make_view(cache, raw, parent, tmp_path / 'view.json')
    with pytest.raises(FileExistsError):make_view(cache, raw, parent, path)
    with pytest.raises(ValueError, match='directory must already exist'):
        make_view(cache, raw, parent, tmp_path / 'missing' / 'view.json')
    before = sha256(cache)
    data = json.loads(raw.read_text());data['episodes'][0]['outcome']['success'] = False
    raw.write_text(json.dumps(data))
    with pytest.raises(ValueError, match='reference SHA256'):
        validate_retention_view(path)
    assert sha256(cache) == before
