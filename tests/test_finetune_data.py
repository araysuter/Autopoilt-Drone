"""Actual RGB, immutable provenance and unchanged causal sampling semantics."""
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest

from drone_nav.finetune_data import RawRGBSequenceDataset, FRAME_BYTES
from drone_nav.recovery_features import RecoverySequenceDataset, sha256
from drone_nav.retention_features import RetentionSequenceDataset


def recipe(root, *, source="dagger", n=5, seed=800000, retained=False):
    """Small prevalidated-recipe stand-in; real validators are unchanged."""
    root.mkdir()
    frames = np.zeros((n + 2, 224, 224, 3), np.uint8)
    frames[:n] = np.arange(n, dtype=np.uint8)[:, None, None, None]
    frames[n:] = 250  # Allocated source tails are not observations.
    frame_path = root / "frames.npy"
    np.save(frame_path, frames)
    raw_episode = {"episode_id": "recorded-flight", "n": n, "seed": seed,
                   "scene_id": f"family:{seed}", "frames": "frames.npy",
                   "hashes": {"frames": sha256(frame_path)}}
    raw = root / "raw.json"
    raw.write_text(json.dumps({"split": "train", "episodes": [raw_episode]}))
    rows = np.arange(n, dtype=np.int64)
    mask = rows % 2 == 0
    selected = rows[mask]
    indices = np.arange(len(selected), dtype=np.int64)
    cached = {**raw_episode, "episode_id": "anchor-00000" if source == "anchor" else "recorded-flight",
              "source_episode_index": 0, "scene_group_id": raw_episode["scene_id"],
              "source_name": source, "endpoint_indices": indices, "focus_endpoint_indices": indices[-1:],
              "background_endpoint_indices": indices[:-1]}
    cls = RetentionSequenceDataset if retained else RecoverySequenceDataset
    value = cls.__new__(cls)
    value.context_length, value.split = 128, "train"
    value.paths = [root / "cache.json"]
    value.cache_manifests = [{"source_name": source, "episodes": [cached],
                             "raw_source_ref" if source == "anchor" else "source_ref":
                                 {"path": str(raw), "sha256": sha256(raw)}}]
    value.episodes = [cached]
    value.endpoints = np.column_stack((np.zeros(len(selected), np.int64), selected))
    value.endpoints.flags.writeable = False
    actions = np.zeros((n, 9), np.float32)
    actions[1:, 0] = rows[1:] / 1000
    actions[1:, -1] = 1
    if source == "anchor":
        actions[:] = 0
    arrays = {"features": np.full((n, 3840), 999., np.float32),
              "states": np.repeat(rows[:, None], 13, axis=1).astype(np.float32),
              "actions": actions, "targets": np.repeat(rows[:, None, None], 9, axis=1).reshape(n, 3, 3).astype(np.float32),
              "mask": mask, "focus_mask": mask & (rows == selected[-1])}
    value._arrays, value._resident = [arrays], True
    value.source_names, value.base_epoch_samples, value.epoch_samples = [source], len(selected), len(selected)
    value.manifest_hash = "exact-original-recipe"
    value.scene_ids, value.scene_seeds, value.resident_bytes = {cached["scene_id"]}, {seed}, 0
    if retained:
        extra = np.arange(n, dtype=np.int64) + len(selected)
        value.episodes.append({**cached, "source_name": "retention", "retention_source_episode_index": 0,
                               "endpoint_indices": extra, "focus_endpoint_indices": np.empty(0, np.int64),
                               "background_endpoint_indices": extra})
        value._arrays.append(arrays)
        value.endpoints = np.concatenate((value.endpoints, np.column_stack((np.ones(n, np.int64), rows))))
        value.source_names = [source, "retention"]
    return value


def test_raw_rgb_windows_preserve_invalid_history_padding_actions_and_endpoint_targets(tmp_path):
    old = recipe(tmp_path / "old")
    wrapped = RawRGBSequenceDataset(old)
    indices = [2, 0]
    images, states, actions, lengths, targets = wrapped.batch(indices)
    baseline = old.batch(indices)
    assert images.dtype == np.uint8 and images.shape == (2, 128, 224, 224, 3)
    np.testing.assert_array_equal(images[0, :5, 0, 0, 0], [0, 1, 2, 3, 4])
    assert not old._arrays[0]["mask"][1]  # Invalid label stays visible in history.
    assert not images[0, 5:].any() and not images[1, 1:].any()
    for actual, expected in zip((states, actions, lengths, targets), baseline[1:]):
        np.testing.assert_array_equal(actual, expected)
    assert actions[0, 1, 0] == old._arrays[0]["actions"][1, 0]
    assert not actions[1].any()
    assert wrapped.endpoints is old.endpoints
    assert wrapped.source_labels(indices) == old.source_labels(indices)
    assert wrapped.cache_info()["student_input"] == "actual_raw_rgb_uint8_not_cached_features"


def test_full_late_window_truncates_at_128_without_sampling_or_history_change(tmp_path):
    old = recipe(tmp_path / "late", n=131)
    wrapped = RawRGBSequenceDataset(old)
    batch = wrapped.batch([len(old) - 1])
    assert batch[3].tolist() == [128]
    np.testing.assert_array_equal(batch[0][0, :, 0, 0, 0], np.arange(3, 131, dtype=np.uint8))
    for actual, expected in zip(batch[1:], old.batch([len(old) - 1])[1:]):
        np.testing.assert_array_equal(actual, expected)


def test_anchor_raw_reference_and_separate_teacher_endpoint_features(tmp_path):
    old = recipe(tmp_path / "anchor", source="anchor")
    wrapped = RawRGBSequenceDataset(old)
    images, _, actions, lengths, _ = wrapped.batch([1])
    assert lengths.tolist() == [3] and not actions.any()
    assert images[0, 2, 0, 0, 0] == 2
    features, states = wrapped.endpoint_features([1])
    assert features.shape == (1, 3840) and np.all(features == 999.)
    np.testing.assert_array_equal(states, old._arrays[0]["states"][[2]])


def test_retention_alias_and_composed_owner_use_same_actual_rgb(tmp_path):
    retained = recipe(tmp_path / "old", retained=True)
    new = recipe(tmp_path / "new", seed=850000)
    composed = RecoverySequenceDataset.__new__(RecoverySequenceDataset)
    composed.__dict__.update(retained.__dict__)
    composed.episodes = [*retained.episodes, *new.episodes]
    composed._episode_owners = [(retained, i) for i in range(len(retained.episodes))] + [(new, 0)]
    composed.endpoints = np.concatenate((retained.endpoints, new.endpoints + [len(retained.episodes), 0]))
    composed._episode_arrays = lambda index: composed._episode_owners[index][0]._episode_arrays(composed._episode_owners[index][1])
    wrapped = RawRGBSequenceDataset(composed)
    retained_endpoint = len(retained.endpoints) - 1
    values = wrapped.batch([retained_endpoint, len(retained)])
    np.testing.assert_array_equal(values[0][0, :5, 0, 0, 0], np.arange(5))
    assert wrapped.source_labels([retained_endpoint, len(retained)]) == ["retention", "dagger"]
    assert wrapped._raw_by_episode[0] == wrapped._raw_by_episode[1]
    assert len(wrapped.raw_frame_refs) == 2


def test_delegates_exact_sampler_without_reseeding_or_resampling(tmp_path):
    old = recipe(tmp_path / "source")
    wrapped = RawRGBSequenceDataset(old)
    kwargs = {"source_weights": {"dagger": 1.}, "focus_fraction": .5, "num_samples": 20}
    np.testing.assert_array_equal(wrapped.epoch_order(17, **kwargs), old.epoch_order(17, **kwargs))
    sentinel = np.array([2, 0, 2])
    with patch.object(old, "epoch_order", return_value=sentinel) as sampler:
        assert wrapped.epoch_order(9, num_samples=246325) is sentinel
        sampler.assert_called_once_with(9, num_samples=246325)


def test_hash_changes_path_escape_and_source_identity_fail_closed(tmp_path):
    old = recipe(tmp_path / "source")
    frame_path = tmp_path / "source" / "frames.npy"
    wrapped = RawRGBSequenceDataset(old)
    wrapped.batch([0])
    frames = np.load(frame_path)
    frames[0, 0, 0, 0] = 99
    np.save(frame_path, frames)
    with pytest.raises(ValueError, match="changed after"):
        wrapped.batch([0])
    with pytest.raises(ValueError, match="array SHA256"):
        RawRGBSequenceDataset(old).batch([0])
    raw = Path(old.cache_manifests[0]["source_ref"]["path"])
    data = json.loads(raw.read_text())
    data["episodes"][0]["frames"] = "../outside.npy"
    raw.write_text(json.dumps(data))
    old.cache_manifests[0]["source_ref"]["sha256"] = sha256(raw)
    with pytest.raises(ValueError, match="safe relative"):
        RawRGBSequenceDataset(old)
    data["episodes"][0]["frames"] = "frames.npy"
    data["episodes"][0]["seed"] += 1
    raw.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="manifest SHA256"):
        RawRGBSequenceDataset(old)
    old.cache_manifests[0]["source_ref"]["sha256"] = sha256(raw)
    with pytest.raises(ValueError, match="episode seed"):
        RawRGBSequenceDataset(old)


def test_compressed_lru_roundtrip_budget_and_preallocation_rejection(tmp_path):
    old = recipe(tmp_path / "source")
    wrapped = RawRGBSequenceDataset(old, max_compressed_ram_gib=2000 / 1024**3)
    baseline = RawRGBSequenceDataset(old).batch([2])
    first = wrapped.batch([2])
    second = wrapped.batch([2])
    np.testing.assert_array_equal(first[0], baseline[0])
    np.testing.assert_array_equal(second[0], baseline[0])
    info = wrapped.cache_info()
    assert 0 < info["compressed_accounted_bytes"] <= 2000
    assert info["compressed_entries"] < 5  # Evicts rather than exceeding cap.
    wrapped.batch([0])
    wrapped.batch([0])
    assert wrapped.cache_info()["cache_hits"] > 0
    wrapped.close()
    assert wrapped.cache_info()["compressed_accounted_bytes"] == 0
    too_small = RawRGBSequenceDataset(old, max_batch_bytes=128 * FRAME_BYTES - 1)
    with patch("drone_nav.finetune_data.np.zeros", side_effect=AssertionError("allocated before check")):
        with pytest.raises(MemoryError, match="allocation budget"):
            too_small.batch([0])


def test_configuration_and_rgb_dtype_shape_are_explicit(tmp_path):
    old = recipe(tmp_path / "source")
    for kwargs in ({"max_compressed_ram_gib": -1}, {"max_compressed_ram_gib": float("nan")},
                   {"max_batch_bytes": 0}, {"max_mapped_episodes": 0}):
        with pytest.raises(ValueError):
            RawRGBSequenceDataset(old, **kwargs)
    with pytest.raises(TypeError):
        RawRGBSequenceDataset(object())
    old.context_length = 64
    with pytest.raises(ValueError, match="context128"):
        RawRGBSequenceDataset(old)
    old.context_length = 128
    frame_path = tmp_path / "source" / "frames.npy"
    np.save(frame_path, np.zeros((7, 224, 224, 3), np.float32))
    with pytest.raises(ValueError, match="uint8"):
        RawRGBSequenceDataset(old, check_hashes=False).batch([0])
