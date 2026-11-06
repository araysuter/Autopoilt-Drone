"""CPU contract tests; actual MPS execution is separately required on Studio."""
import json
import numpy as np
import pytest
import torch

from drone_nav.levit_sweep_training import (
    cpu_tree, eligible_spans, finite_gradients, load_episode,
    manifest_records, replacement_frames, digest, recovery_slot, forward_chunk,
)


@pytest.mark.parametrize('frames', [1, 127, 128, 511, 512, 601, 1024, 3500])
def test_fixed_exposure_budget(frames):
    replaced = replacement_frames(frames, 128)
    assert 0 <= replaced <= frames // 4
    assert replaced % 128 == 0
    assert replaced // 128 + (frames - replaced + 127) // 128 == (frames + 127) // 128
    assert replaced + (frames - replaced) == frames


def test_eligible_spans_preserve_gaps_and_edges():
    assert eligible_spans(np.array([True, True, False, True, False, True], dtype=bool)) == [(0, 2), (3, 4), (5, 6)]
    assert eligible_spans(np.array([], dtype=bool)) == []
    with pytest.raises(ValueError):
        eligible_spans(np.array([0, 1]))


def test_finite_gradients_requires_all_trainable_parameters():
    model = torch.nn.Linear(3, 2)
    with pytest.raises(RuntimeError, match='without gradient'):
        finite_gradients(model)
    model(torch.ones(1, 3)).sum().backward()
    finite_gradients(model)
    model.weight.grad[0, 0] = float('nan')
    with pytest.raises(RuntimeError, match='Non-finite'):
        finite_gradients(model)


def test_cpu_checkpoint_snapshot_has_no_live_tensor_aliases():
    source = torch.ones(2, requires_grad=True)
    snapshot = cpu_tree({'model': [source], 'rng': (source,)})
    with torch.no_grad():
        source.zero_()
    assert snapshot['model'][0].tolist() == [1, 1]
    assert snapshot['rng'][0].tolist() == [1, 1]
    assert not snapshot['model'][0].requires_grad


def write_episode(tmp_path, mask=None):
    directory = tmp_path / 'episode'
    directory.mkdir()
    n = len(mask) if mask is not None else 2
    values = dict(frames=np.zeros((n, 224, 224, 3), dtype=np.uint8),
                  state=np.zeros((n, 13), dtype=np.float32),
                  previous_actions=np.zeros((n, 4), dtype=np.float32),
                  actions=np.zeros((n, 4), dtype=np.float32))
    if mask is not None:
        values['eligible_for_training'] = mask
    arrays = directory / 'arrays.npz'
    np.savez_compressed(arrays, **values)
    manifest = tmp_path / 'manifest.json'
    manifest.write_text(json.dumps(dict(status='complete', split='train', episodes=[dict(
        directory='episode', seed=100, eligible_for_training=True,
        files={'arrays.npz': {'sha256': digest(arrays)}})])))
    return manifest, arrays


def test_manifest_hash_and_seed_overlap_fail_closed(tmp_path):
    manifest, arrays = write_episode(tmp_path)
    records = manifest_records(manifest, 'train', set(), lambda: None)
    assert records[0]['frames'] == 2
    with pytest.raises(ValueError, match='overlapping'):
        manifest_records(manifest, 'train', {100}, lambda: None)
    arrays.write_bytes(b'changed')
    with pytest.raises(ValueError, match='hash mismatch'):
        manifest_records(manifest, 'train', set(), lambda: None)


def test_recovery_only_uses_contiguous_eligible_windows(tmp_path):
    mask = np.r_[np.ones(128, dtype=bool), False, np.ones(127, dtype=bool)]
    manifest, _ = write_episode(tmp_path, mask)
    records = manifest_records(manifest, 'train', set(), lambda: None, recovery=True)
    assert records[0]['spans'] == [(0, 128), (129, 256)]


def test_loader_rejects_nonfinite_targets(tmp_path):
    _, arrays = write_episode(tmp_path)
    with np.load(arrays) as source:
        values = {k: source[k] for k in source.files}
    values['actions'][0, 0] = np.nan
    np.savez(arrays, **values)
    with pytest.raises(ValueError, match='Invalid actions'):
        load_episode(arrays)


def test_short_recovery_slot_repeats_only_valid_span_and_resets():
    data = {'state': torch.arange(6).view(6, 1).float(),
            'images': torch.arange(6).view(6, 1),
            'previous_actions': torch.zeros(6, 1), 'actions': torch.arange(6).view(6, 1).float()}
    slot, repeats = recovery_slot(data, 2, 5, size=8)
    assert slot['actions'].flatten().tolist() == [2, 3, 4, 2, 3, 4, 2, 3]
    assert slot['_reset'].tolist() == [True, False, False, True, False, False, True, False]
    assert repeats == 5
    class TinyPolicy:
        def initial_state(self, batch):
            return torch.zeros(batch, 1)
        def encode(self, images):
            return images.float()
        def forward_encoded(self, visual, state, previous, hidden):
            hidden = hidden + visual
            return hidden, hidden
    prediction, _ = forward_chunk(TinyPolicy(), slot, torch.full((1, 1), 999.))
    assert prediction.flatten().tolist() == [2, 5, 9, 2, 5, 9, 2, 5]
