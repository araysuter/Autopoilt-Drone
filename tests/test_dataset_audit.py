"""Audit overlays preserve chronology while quarantining only declared labels."""
import json

import numpy as np
import pytest

from drone_nav import dataset_audit as audit
from drone_nav.planner_data import file_hash


def test_conservative_target_mask_preserves_failed_corrective_observations():
    episode = {'n': 5, 'collection_mode': 'corrective', 'outcome': {'success': False}}
    valid = np.array([True, False, True, True, True])
    names = np.array(['original_route', 'unsafe_origin', 'replanned_route', 'at_goal', 'original_route'])
    mask, reasons = audit.target_mask(episode, valid, names, original=False)
    np.testing.assert_array_equal(mask, [True, False, False, True, True])
    assert reasons == {'included': 3, 'invalid_expert_target': 1, 'provisional_recovery_cache_quarantine': 1}
    episode['collection_mode'] = 'expert'
    mask, reasons = audit.target_mask(episode, valid, names, original=True)
    assert not mask.any()
    assert reasons['original_failed_expert_episode'] == 3


def test_overlay_retains_original_indexes_and_does_not_mask_jumps(tmp_path, monkeypatch):
    source = tmp_path/'source'
    source.mkdir()
    n = 4
    targets = np.zeros((n, 3, 3), np.float32)
    targets[2, :, 0] = 2
    arrays = {'states': np.zeros((n, 13), np.float32), 'targets': targets,
              'timestamps': np.arange(n, dtype=np.float64)/10,
              'frames': np.zeros((n, 2, 2, 3), np.uint8),
              'expert_valid': np.array([True, False, True, True]),
              'expert_status': np.array([0, 1, 0, 2], np.uint8)}
    for key, values in arrays.items():
        np.save(source/f'{key}.npy', values)
    episode = {'n': n, 'scene_id': 'scene:1', 'seed': 1, 'family': 'scene',
               'collection_mode': 'corrective', 'outcome': {'success': False},
               'expert_status_legend': {'0': 'original_route', '1': 'unsafe_origin', '2': 'replanned_route'},
               **{key: f'{key}.npy' for key in arrays}}
    manifest = {'split': 'train', 'contract': 'test', 'contract_hash': 'test', 'episodes': [episode]}
    path = source/'manifest.json'
    path.write_text(json.dumps(manifest))
    before = {p.name: file_hash(p) for p in source.iterdir()}
    monkeypatch.setattr(audit, 'validate_manifest', lambda p, check_hashes: manifest)
    output = tmp_path/'audit'
    report = audit.audit_source('corrective_train', path, output)
    record = report['episodes'][0]
    np.testing.assert_array_equal(np.load(output/record['mask']), [True, False, True, False])
    assert record['n'] == n and record['diagnostics']['target_jump_over_1m'] == 2
    assert record['mask_sha256'] == file_hash(output/record['mask'])
    assert report['source_manifest_sha256'] == before['manifest.json']
    assert before == {p.name: file_hash(p) for p in source.iterdir()}
    with pytest.raises(FileExistsError):
        audit.audit_source('corrective_train', path, output)


def test_conflict_search_retains_every_image_for_repeated_state(tmp_path):
    # First same-state row has another image; retaining only it would miss 1/2.
    frames = np.zeros((3, 2, 2, 3), np.uint8)
    frames[1:] = 1
    np.save(tmp_path/'frames.npy', frames)
    states = np.zeros((3, 13), np.float32)
    targets = np.zeros((3, 3, 3), np.float32)
    targets[2] = .1
    index = audit.ExactConflictIndex()
    index.add_episode('test', {'frames': 'frames.npy', 'scene_id': 'scene:1'}, tmp_path, states, targets)
    result = index.report()
    assert result['different_target_candidate_image_comparisons'] == 2
    assert result['identical_state_image_different_target_pairs'] == 1
    assert result['examples'][0]['a'][-1] == 1


@pytest.mark.parametrize('bad', ['overlap', 'reserved'])
def test_scene_leakage_blocks_audit_before_array_reads(tmp_path, bad):
    paths = {}
    for name, split, scene, seed in [('original_train', 'train', 'x:1', 600001 if bad == 'reserved' else 1),
                                    ('original_validation', 'validation', 'x:1' if bad == 'overlap' else 'x:2', 2)]:
        path = tmp_path/f'{name}.json'
        path.write_text(json.dumps({'split': split, 'episodes': [{'scene_id': scene, 'seed': seed}]}))
        paths[name] = path
    with pytest.raises(ValueError, match='scene split leakage'):
        audit.audit_sources(paths, tmp_path/'audit')
