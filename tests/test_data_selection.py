"""Whole-episode selection preserves immutable payloads and corrective failures."""
import hashlib
import json

import numpy as np
import pytest

from drone_nav.data_selection import SelectedPlannerDataset, select_pair


class Dataset:
    def __init__(self, episodes):
        self.manifest = {"episodes": episodes, "n": sum(episode["n"] for episode in episodes)}
        self.manifest_hash = hashlib.sha256(json.dumps(self.manifest, sort_keys=True).encode()).hexdigest()
        self.resident_bytes = 512
        self.columns = (np.arange(self.manifest["n"]), np.arange(self.manifest["n"]) + 10,
                        np.arange(self.manifest["n"]) + 20)
    def __len__(self):
        return self.manifest["n"]
    def __getitem__(self, index):
        return tuple(column[index] for column in self.columns)
    def batch(self, indices):
        return tuple(column[indices] for column in self.columns)


def episode(seed, *, mode="expert", success=True, n=2, family="grove"):
    value = {"seed": seed, "family": family, "scene_id": f"{family}:{seed}", "n": n,
             "collection_mode": mode, "outcome": {"success": success}}
    return value


def test_failed_experts_removed_corrective_failures_retained_mapping_and_payloads_immutable():
    legacy_failure = episode(4, success=False, n=1)
    del legacy_failure["collection_mode"]
    unknown_outcome = episode(5, n=1)
    del unknown_outcome["outcome"]
    source = Dataset([episode(1), episode(2, success=False, n=3),
                      episode(3, mode="corrective", success=False), legacy_failure, unknown_outcome])
    original = json.dumps(source.manifest, sort_keys=True)
    view = SelectedPlannerDataset(source)
    assert len(source) == 9 and len(view) == 5
    assert view.source_dataset is source
    assert json.dumps(source.manifest, sort_keys=True) == original
    assert view.manifest["n"] == 5 and len(view.manifest["episodes"]) == 3
    assert view.scene_ids == {"grove:1", "grove:3", "grove:5"}
    assert view.selection["excluded_scene_ids"] == ["grove:2", "grove:4"]
    assert view.selection["excluded_sample_count"] == 4
    assert view.selection["retained_failed_corrective_episode_count"] == 1
    assert view.resident_bytes == source.resident_bytes + 5 * 8
    for actual, expected in zip(view.batch([4, 2, 0, 2]), source.batch([8, 5, 0, 5])):
        np.testing.assert_array_equal(actual, expected)
    assert view[2] == source[5] and view[-1] == source[8]
    assert view.selection == SelectedPlannerDataset(source).selection
    with pytest.raises(IndexError):
        view.batch([5])
    with pytest.raises(IndexError):
        view[-6]


def test_selection_preserves_reserved_source_seeds_even_when_overlap_would_be_excluded():
    train = Dataset([episode(1), episode(2, success=False)])
    validation = Dataset([episode(2, success=False), episode(3)])
    with pytest.raises(ValueError, match="source seed sets overlap"):
        select_pair(train, validation)


def test_validation_expert_failure_excluded_and_corrective_failure_kept():
    train = Dataset([episode(1), episode(2, success=False)])
    validation = Dataset([episode(100), episode(101, success=False), episode(102, mode="corrective", success=False)])
    train_view, val_view = select_pair(train, validation)
    assert train_view.selection["selected_episode_count"] == 1
    assert val_view.selection["selected_episode_count"] == 2
    assert val_view.selection["excluded_scene_ids"] == ["grove:101"]
    assert "grove:102" in val_view.scene_ids


def test_rejects_empty_selection_and_lost_family_coverage():
    with pytest.raises(ValueError, match="no usable samples"):
        SelectedPlannerDataset(Dataset([episode(1, success=False)]))
    train = Dataset([episode(1), episode(2, family="yard")])
    val = Dataset([episode(100), episode(101, family="yard", success=False)])
    with pytest.raises(ValueError, match="family coverage"):
        select_pair(train, val)
