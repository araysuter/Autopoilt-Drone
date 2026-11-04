"""Origin quotas must preserve the prior update budget and causal payloads."""
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from drone_nav.appearance_sampling import AppearanceSequenceDataset, origin_quotas


def dataset(new=False, validation=False):
    sources = ["dagger", "dagger"] if new else ["anchor", "dagger"] if validation else ["anchor", "dagger", "retention"]
    episodes, endpoints, arrays = [], [], []
    offset = 0
    for index, source in enumerate(sources):
        rows = np.arange(4, dtype=np.int64)
        ids = rows + offset
        episodes.append({"episode_id": f"{new}-{index}", "source_name": source, "seed": index + 100 * new,
                         "endpoint_indices": ids, "focus_endpoint_indices": ids[2:], "background_endpoint_indices": ids[:2]})
        endpoints.extend((index, row) for row in rows)
        features = np.zeros((4, 3840), np.float32)
        features[:, 0] = rows + 10 * index + 100 * new
        states = np.zeros((4, 13), np.float32)
        states[:, 0] = rows
        actions = np.zeros((4, 9), np.float32)
        actions[1:, 0] = rows[1:] / 10
        actions[1:, -1] = 1
        arrays.append({"features": features, "states": states, "actions": actions,
                       "targets": np.full((4, 3, 3), .3, np.float32)})
        offset += 4
    class View(SimpleNamespace):
        def __len__(self):
            return len(self.endpoints)
        def _episode_arrays(self, index):
            return self.arrays[index]
    return View(context_length=2, source_names=sorted(set(sources)), paths=[Path("new" if new else "old")],
        cache_manifests=[], scene_ids={"new" if new else "old"}, scene_seeds={100 if new else 0},
        resident_bytes=100, base_epoch_samples=8, manifest_hash="new" if new else "old", episodes=episodes,
        endpoints=np.asarray(endpoints, np.int64), arrays=arrays)


def test_fixed_quotas_preserve_legacy_sample_and_update_count():
    assert origin_quotas(246325) == {"legacy_anchor": 61581, "retention": 61581,
                                     "old_dagger": 61581, "new_dagger": 61582}
    assert sum(origin_quotas(246325).values()) == 246325
    assert (246325 + 511) // 512 == 482


def test_composition_aliases_arrays_and_preserves_causal_previous_actions():
    old, new = dataset(), dataset(new=True)
    view = AppearanceSequenceDataset(old, new, split="train")
    assert view._episode_arrays(0) is old.arrays[0]
    assert view._episode_arrays(len(old.episodes)) is new.arrays[0]
    assert view.base_epoch_samples == 8 and len(view) == 20
    assert view.resident_bytes == 200 + view.composition_index_bytes
    features, states, actions, lengths, targets = view.batch([len(old) + 3, 0])
    np.testing.assert_array_equal(features[0, :, 0], [102, 103])
    np.testing.assert_array_equal(states[0, :, 0], [2, 3])
    np.testing.assert_array_equal(actions[0, :, 0], new.arrays[0]["actions"][2:4, 0])
    np.testing.assert_array_equal(actions[0, :, -1], [1, 1])
    np.testing.assert_array_equal(actions[1], 0)
    np.testing.assert_array_equal(lengths, [2, 1])
    assert view.source_labels([len(old), 0]) == ["dagger", "anchor"]
    assert view.origin_labels([len(old), 0]) == ["new_dagger", "legacy_anchor"]


def test_sampler_is_deterministic_episode_balanced_and_focus_balanced_for_both_origins():
    view = AppearanceSequenceDataset(dataset(), dataset(new=True), split="train")
    view.base_epoch_samples = 64
    kwargs = dict(source_weights={"anchor": .25, "retention": .25, "dagger": .5}, focus_fraction=.5)
    order = view.epoch_order(17, **kwargs)
    np.testing.assert_array_equal(order, view.epoch_order(17, **kwargs))
    labels = view.origin_labels(order)
    assert {name: labels.count(name) for name in set(labels)} == {name: 16 for name in origin_quotas(64)}
    for episode in view.episodes:
        chosen = order[np.isin(order, episode["endpoint_indices"])]
        expected = 8 if episode["sampling_origin"] == "new_dagger" else 16
        assert len(chosen) == expected
        if episode["source_name"] == "dagger":
            assert np.isin(chosen, episode["focus_endpoint_indices"]).sum() == expected // 2
    assert not np.array_equal(order, view.epoch_order(18, **kwargs))
    with pytest.raises(ValueError, match="unchanged old base"):
        view.epoch_order(17, num_samples=65, **kwargs)
    with pytest.raises(ValueError, match="aggregate"):
        view.epoch_order(17, source_weights={"anchor": .1, "retention": .4, "dagger": .5})


def test_rejects_reclassified_origins_and_duplicate_payloads():
    old, new = dataset(), dataset(new=True)
    new.paths = old.paths
    with pytest.raises(ValueError, match="also belong"):
        AppearanceSequenceDataset(old, new, split="train")
    new = dataset(new=True)
    new.source_names = ["anchor"]
    with pytest.raises(ValueError, match="new DAgger only"):
        AppearanceSequenceDataset(old, new, split="train")
