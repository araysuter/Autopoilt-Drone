"""Causal sequence boundaries, immutable cache recovery, and balanced sampling."""
import json
from unittest.mock import patch

import numpy as np
import pytest

from drone_nav.temporal_data import (AUDIT_SCHEMA, FEATURE_DIM, TemporalSequenceDataset,
    build_feature_cache, estimate_cache_bytes, load_sequence_audit, sha256,
    validate_cache_splits, validate_feature_cache)


def fixture_source(root, name="original_train", lengths=(20, 3), base_seed=10):
    root.mkdir(parents=True)
    episodes, audited = [], []
    for index, n in enumerate(lengths):
        scene = f"fixture:{base_seed + index}"
        arrays = {"frames": np.full((n, 2, 2, 3), 100 + index, np.uint8),
                  "states": np.repeat(np.arange(n, dtype=np.float32)[:, None], 13, axis=1),
                  "targets": np.repeat(np.arange(n, dtype=np.float32)[:, None, None], 9, axis=2).reshape(n, 3, 3),
                  "timestamps": np.arange(n, dtype=np.float64) / 10,
                  "expert_valid": np.ones(n, dtype=np.bool_)}
        if n > 3:
            arrays["expert_valid"][1] = False
        episode = {"n": n, "scene_id": scene, "seed": base_seed + index, "hashes": {}}
        for key, array in arrays.items():
            path = root / f"{index}-{key}.npy"
            np.save(path, array)
            episode[key] = path.name
            episode["hashes"][key] = sha256(path)
        mask = arrays["expert_valid"].copy()
        mask_path = root / f"{index}-mask.npy"
        np.save(mask_path, mask)
        audited.append({"n": n, "scene_id": scene, "mask": mask_path.name,
                        "mask_sha256": sha256(mask_path), "included_count": int(mask.sum()), "reason_counts": {}})
        episodes.append(episode)
    manifest = root / "source.json"
    manifest.write_text(json.dumps({"split": name.rsplit("_", 1)[1], "episodes": episodes,
                                    "contract_hash": "source-contract", "environment_metadata": {"test": True}}))
    audit = root / "audit.json"
    audit.write_text(json.dumps({"schema_version": AUDIT_SCHEMA, "source_name": name,
        "source_manifest": str(manifest.resolve()), "source_manifest_sha256": sha256(manifest), "episodes": audited}))
    parent = root.parent / "parent.pt"
    parent.write_bytes(b"immutable parent")
    return audit, parent


def fake_encode(frames):
    return np.repeat(frames[:, 0, 0, :1].astype(np.float32), FEATURE_DIM, axis=1)


def build(audit, parent, out, encode=fake_encode, **kwargs):
    # These fixtures bypass renderer validation; real builds use validate_manifest
    # including all original source hashes and exact renderer/dynamics metadata.
    with patch("drone_nav.planner_data.validate_manifest", side_effect=lambda p, **kw: json.loads(p.read_text())):
        return build_feature_cache(audit, out, encode, parent_checkpoint=parent,
            expected_parent_sha256=sha256(parent), encoder_sha256="frozen-encoder", device="test", _test_mode=True, **kwargs)


def test_causal_windows_keep_invalid_past_rows_and_never_cross_episode(tmp_path):
    audit, parent = fixture_source(tmp_path / "source")
    cache = build(audit, parent, tmp_path / "cache")
    data = TemporalSequenceDataset(cache, resident=True, max_ram_gib=.1)
    assert len(data) == 22
    assert data.episodes[0]["n"] == 20  # No source-row compaction.
    features, states, lengths, targets = data.batch([0, 1, 17, 19])
    np.testing.assert_array_equal(lengths, [1, 3, 16, 1])
    np.testing.assert_array_equal(states[1, :3, 0], [0, 1, 2])  # Invalid label row 1 remains observed.
    np.testing.assert_array_equal(states[2, :16, 0], np.arange(3, 19))
    assert np.all(states[0, 1:] == 0) and np.all(features[3, 1:] == 0)
    np.testing.assert_array_equal(targets[:, 0, 0], [0, 2, 18, 0])
    assert features[3, 0, 0] == 101
    assert data.resident_bytes == estimate_cache_bytes(cache)
    with pytest.raises(ValueError, match="explicit"):
        TemporalSequenceDataset(cache, resident=True)
    with pytest.raises(MemoryError):
        TemporalSequenceDataset(cache, resident=True, max_ram_gib=1e-8)


def test_batch_resume_preserves_completed_rows_and_rejects_parent_change(tmp_path):
    audit, parent = fixture_source(tmp_path / "source", lengths=(5,))
    calls, now = [], [0.]
    def encoder(frames):
        calls.append(len(frames))
        now[0] += 2.
        return fake_encode(frames)
    with patch("drone_nav.temporal_data.time.monotonic", side_effect=lambda: now[0]):
        path = build(audit, parent, tmp_path / "cache", encode=encoder, batch_size=2, max_seconds=1)
    assert json.loads(path.read_text())["status"] == "building"
    assert calls == [2]
    path = build(audit, parent, tmp_path / "cache", encode=encoder, batch_size=2)
    assert calls == [2, 2, 1]
    assert validate_feature_cache(path)["status"] == "complete"
    # A fully completed resume invokes no encoder.
    build(audit, parent, tmp_path / "cache", encode=lambda frames: pytest.fail("re-encoded"))
    parent.write_bytes(b"different")
    with pytest.raises(ValueError, match="identity"):
        build(audit, parent, tmp_path / "cache")


def test_tampered_partial_is_rejected(tmp_path):
    audit, parent = fixture_source(tmp_path / "source", lengths=(5,))
    now = [0.]
    def encoder(frames):
        now[0] += 2
        return fake_encode(frames)
    with patch("drone_nav.temporal_data.time.monotonic", side_effect=lambda: now[0]):
        build(audit, parent, tmp_path / "cache", encode=encoder, batch_size=2, max_seconds=1)
    partial = np.load(tmp_path / "cache/episodes/00000/features.partial.npy", mmap_mode="r+")
    partial[0, 0] += 1
    partial.flush()
    with pytest.raises(ValueError, match="partial feature SHA256"):
        build(audit, parent, tmp_path / "cache")


def test_exact_source_and_episode_balance(tmp_path):
    a, parent = fixture_source(tmp_path / "a", lengths=(2, 20))
    b, parent = fixture_source(tmp_path / "b", name="corrective_train", lengths=(3,), base_seed=30)
    caches = [build(a, parent, tmp_path / "ca"), build(b, parent, tmp_path / "cb")]
    data = TemporalSequenceDataset(caches)
    order = data.epoch_order(17, num_samples=80)
    np.testing.assert_array_equal(order, data.epoch_order(17, num_samples=80))
    episodes = data.endpoints[order, 0]
    np.testing.assert_array_equal(np.bincount(episodes), [30, 30, 20])
    assert len(np.unique(order[episodes == 0])) == 2
    with pytest.raises(ValueError, match="source weights"):
        data.epoch_order(0, source_weights={"missing": 1})


def test_split_overlap_parent_mismatch_and_timestamp_gaps_rejected(tmp_path):
    a, parent = fixture_source(tmp_path / "a", lengths=(3,))
    b, parent = fixture_source(tmp_path / "b", name="original_validation", lengths=(3,), base_seed=40)
    train, val = build(a, parent, tmp_path / "ca"), build(b, parent, tmp_path / "cb")
    assert validate_cache_splits(train, val)[0][0]["split"] == "train"
    value = json.loads(val.read_text())
    value["episodes"][0]["seed"] = 10
    val.write_text(json.dumps(value))
    with pytest.raises(ValueError, match="overlap"):
        validate_cache_splits(train, val)
    value["episodes"][0]["seed"] = 40
    value["parent_checkpoint_sha256"] = "other"
    val.write_text(json.dumps(value))
    with pytest.raises(ValueError, match="parent_checkpoint"):
        validate_cache_splits(train, val)
    timestamps = np.load(tmp_path / "ca/episodes/00000/timestamps.npy", mmap_mode="r+")
    timestamps[2] = .3
    timestamps.flush()
    with pytest.raises(ValueError, match="10 Hz"):
        validate_feature_cache(train, check_hashes=False)


def test_cache_and_audit_tampering_fail_closed(tmp_path):
    audit, parent = fixture_source(tmp_path / "source", lengths=(5,))
    path = build(audit, parent, tmp_path / "cache")
    features = np.load(tmp_path / "cache/episodes/00000/features.npy", mmap_mode="r+")
    features[0, 0] += 1
    features.flush()
    with pytest.raises(ValueError, match="SHA256"):
        validate_feature_cache(path)
    value = json.loads(audit.read_text())
    mask = np.load(audit.parent / value["episodes"][0]["mask"])
    mask[1] = True
    np.save(audit.parent / value["episodes"][0]["mask"], mask)
    value["episodes"][0]["mask_sha256"] = sha256(audit.parent / value["episodes"][0]["mask"])
    value["episodes"][0]["included_count"] += 1
    audit.write_text(json.dumps(value))
    with patch("drone_nav.planner_data.validate_manifest", side_effect=lambda p, **kw: json.loads(p.read_text())):
        with pytest.raises(ValueError, match="invalid expert endpoint"):
            load_sequence_audit(audit)


def test_encoder_implementation_hash_is_required_and_bound_to_source(tmp_path):
    from drone_nav.temporal_data import encoder_implementation_sha256
    audit, parent = fixture_source(tmp_path / "source", lengths=(3,))
    path = build(audit, parent, tmp_path / "cache")
    value = json.loads(path.read_text())
    assert value["encode_implementation_sha256"] == encoder_implementation_sha256()
    value["encode_implementation_sha256"] = "stale implementation"
    path.write_text(json.dumps(value))
    with pytest.raises(ValueError, match="implementation SHA256"):
        validate_feature_cache(path)


def test_calibration_reports_streaming_and_zero_residual_errors(capsys):
    import runpy
    from pathlib import Path
    compare = runpy.run_path(str(Path(__file__).parents[1] / "scripts/cache-temporal-features.py"))["calibration_parity_metrics"]
    features = np.ones((8, FEATURE_DIM), np.float32)
    output = np.ones((8, 3, 3), np.float32)
    perturbed = output.copy()
    perturbed[0, 0, 0] += 1e-6
    metrics = compare(features, features, output, perturbed, output)
    assert 0 < metrics["cached_zero_vs_stream_parent_max_abs"] < 1e-5
    assert metrics["stream_batch_feature_max_abs"] == 0
    assert "streaming_parity" in capsys.readouterr().out
    with pytest.raises(AssertionError):
        compare(features, features, output, output + 1e-3, output)
