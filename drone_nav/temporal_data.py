"""Immutable FP32 frozen-encoder caches and causal simulator sequences.

Audits select training endpoints, never observation rows. A sequence ending at
row r includes every consecutive 10 Hz observation in [max(0,r-15),r], even
when an earlier row has an invalid expert label. Padding follows the prefix.
"""
from __future__ import annotations

from collections import OrderedDict
import hashlib
import json
import math
import os
from pathlib import Path
import time

import numpy as np

CACHE_SCHEMA = "planner-temporal-feature-cache-v1"
AUDIT_SCHEMA = "planner-sequence-audit-v1"
FEATURE_DIM = 3840
CONTEXT_LENGTH = 16
STATE_DIM = 13
SAMPLE_HZ = 10


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def encoder_implementation_sha256():
    """Bind caches to the exact parent normalization/pool and encode code."""
    root = Path(__file__).resolve().parent
    return hashlib.sha256(json.dumps(
        {name: sha256(root / name) for name in ("temporal_model.py", "planner_model.py")},
        sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def _path(root, name):
    result = (Path(root) / name).resolve()
    if not result.is_relative_to(Path(root).resolve()):
        raise ValueError("array path leaves its manifest directory")
    return result


def _json_atomic(path, value):
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("w") as stream:
        json.dump(value, stream, indent=2, sort_keys=True)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, path)


def _npy_atomic(path, value):
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("wb") as stream:
        np.save(stream, value, allow_pickle=False)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, path)


def load_sequence_audit(path, *, check_source_hashes=True):
    """Validate source and mask provenance without modifying original arrays."""
    from .planner_data import validate_manifest
    path = Path(path).resolve()
    audit = json.loads(path.read_text())
    if audit.get("schema_version") != AUDIT_SCHEMA:
        raise ValueError("incompatible temporal audit schema")
    name = audit.get("source_name")
    if name not in ("original_train", "original_validation", "corrective_train", "corrective_validation"):
        raise ValueError("unsupported audited source name")
    source_path = Path(audit["source_manifest"])
    if not source_path.is_absolute() or sha256(source_path) != audit["source_manifest_sha256"]:
        raise ValueError("audit source manifest SHA256 differs")
    source = validate_manifest(source_path, check_hashes=check_source_hashes)
    if source["split"] != name.rsplit("_", 1)[1]:
        raise ValueError("audit source split differs")
    if len(audit.get("episodes", [])) != len(source["episodes"]):
        raise ValueError("audit does not preserve every source episode")
    masks = []
    for episode, selected in zip(source["episodes"], audit["episodes"]):
        n = episode["n"]
        if selected["scene_id"] != episode["scene_id"] or selected["n"] != n:
            raise ValueError("audit source episode order or row count differs")
        mask_path = _path(path.parent, selected["mask"])
        if sha256(mask_path) != selected["mask_sha256"]:
            raise ValueError("audit mask SHA256 differs")
        mask = np.load(mask_path, allow_pickle=False)
        if mask.dtype != np.bool_ or mask.shape != (n,) or int(mask.sum()) != selected["included_count"]:
            raise ValueError("invalid audit endpoint mask")
        if "expert_valid" in episode:
            valid = np.load(_path(source_path.parent, episode["expert_valid"]), mmap_mode="r", allow_pickle=False)[:n]
            if (mask & ~valid).any():
                raise ValueError("audit includes invalid expert endpoint")
        masks.append(mask)
    return audit, source, masks


def build_feature_cache(audit_path, output_dir, encode_frames, *, parent_checkpoint,
                        expected_parent_sha256, encoder_sha256, batch_size=64,
                        max_seconds=300., check_source_hashes=True,
                        device="mps", _test_mode=False, progress_callback=None,
                        encode_implementation_sha256=None):
    """Build on the source host; ``encode_frames`` maps uint8 NHWC to FP32.

    Completed episodes and partial episode progress are atomic. A deadline is
    checked after each inference batch (after audit validation); resume verifies the full identity and
    never repeats completed rows. Partial features are unpublished until the
    episode is complete. Production callers must supply the Studio MPS encoder.
    """
    if device != "mps" and not _test_mode:
        raise ValueError("temporal feature caching requires Studio MPS")
    if not isinstance(batch_size, int) or batch_size < 1 or not math.isfinite(max_seconds) or max_seconds <= 0:
        raise ValueError("batch size and max_seconds must be positive")
    started = time.monotonic()
    parent_checkpoint = Path(parent_checkpoint).resolve()
    if sha256(parent_checkpoint) != expected_parent_sha256:
        raise ValueError("parent checkpoint SHA256 differs")
    audit_path = Path(audit_path).resolve()
    # Validate source structure up front, then hash only episodes consumed in
    # this invocation. Repeated bounded resumes must not rehash all RGB data.
    audit, source, masks = load_sequence_audit(audit_path, check_source_hashes=False)
    output_dir = Path(output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    identity = {"schema_version": CACHE_SCHEMA, "source_name": audit["source_name"],
                "split": source["split"], "source_manifest": audit["source_manifest"],
                "source_manifest_sha256": audit["source_manifest_sha256"],
                "audit_path": str(audit_path), "audit_sha256": sha256(audit_path),
                "parent_checkpoint": str(parent_checkpoint), "parent_checkpoint_sha256": expected_parent_sha256,
                "encoder_sha256": encoder_sha256,
                "encode_implementation_sha256": encode_implementation_sha256 or encoder_implementation_sha256(),
                "feature_dim": FEATURE_DIM,
                "feature_dtype": "float32", "context_length": CONTEXT_LENGTH, "sample_hz": SAMPLE_HZ,
                "state_dim": STATE_DIM, "source_contract_hash": source.get("contract_hash"),
                "source_environment_metadata": source.get("environment_metadata"), "device": device}
    manifest_path = output_dir / "manifest.json"
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text())
        if any(manifest.get(k) != v for k, v in identity.items()):
            raise ValueError("cache resume identity differs")
        validate_feature_cache(manifest_path, check_hashes=True, require_complete=False)
    else:
        manifest = {**identity, "episodes": [], "status": "building", "n": 0, "included_count": 0}
        _json_atomic(manifest_path, manifest)
    root = Path(audit["source_manifest"]).parent
    started = time.monotonic()
    for index, (episode, mask) in enumerate(zip(source["episodes"], masks)):
        if index < len(manifest["episodes"]):
            continue
        if time.monotonic() - started >= max_seconds:
            break
        n = episode["n"]
        if check_source_hashes:
            for key in ("frames", "states", "targets", "timestamps"):
                if sha256(_path(root, episode[key])) != episode["hashes"][key]:
                    raise ValueError(f"source {key} SHA256 differs")
        folder = output_dir / f"episodes/{index:05d}"
        folder.mkdir(parents=True, exist_ok=True)
        partial_path, progress_path = folder / "features.partial.npy", folder / "progress.json"
        progress_identity = {"identity_sha256": hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest(),
                             "scene_id": episode["scene_id"], "n": n}
        completed = 0
        if progress_path.exists() and not partial_path.exists() and (folder / "features.npy").exists():
            os.replace(folder / "features.npy", partial_path)
        if progress_path.exists():
            progress = json.loads(progress_path.read_text())
            if any(progress.get(k) != v for k, v in progress_identity.items()):
                raise ValueError("partial episode identity differs")
            completed = progress["completed_rows"]
            features = np.load(partial_path, mmap_mode="r+", allow_pickle=False)
            if features.shape != (n, FEATURE_DIM) or features.dtype != np.float32 or not 0 <= completed <= n:
                raise ValueError("invalid partial feature shape or progress")
            if hashlib.sha256(features[:completed].tobytes()).hexdigest() != progress["completed_features_sha256"]:
                raise ValueError("partial feature SHA256 differs")
        else:
            features = np.lib.format.open_memmap(partial_path, mode="w+", dtype=np.float32, shape=(n, FEATURE_DIM))
        partial_digest = hashlib.sha256(features[:completed].tobytes())
        frames = np.load(_path(root, episode["frames"]), mmap_mode="r", allow_pickle=False)
        while completed < n:
            if time.monotonic() - started >= max_seconds:
                break
            end = min(n, completed + batch_size)
            encoded = np.asarray(encode_frames(np.array(frames[completed:end], copy=True)))
            if encoded.dtype != np.float32 or encoded.shape != (end - completed, FEATURE_DIM) or not np.isfinite(encoded).all():
                raise ValueError("encoder must return finite FP32 [B,3840]")
            features[completed:end] = encoded
            features.flush()
            completed = end
            partial_digest.update(encoded.tobytes())
            _json_atomic(progress_path, {**progress_identity, "completed_rows": completed,
                                        "completed_features_sha256": partial_digest.hexdigest()})
            if progress_callback:
                progress_callback({"source_name": audit["source_name"], "episode": index,
                                   "completed_rows": completed, "episode_rows": n})
        del frames
        del features
        if completed != n:
            break
        feature_path = folder / "features.npy"
        os.replace(partial_path, feature_path)
        arrays = {"features": feature_path}
        for key in ("states", "targets", "timestamps"):
            value = np.load(_path(root, episode[key]), mmap_mode="r", allow_pickle=False)[:n]
            _npy_atomic(folder / f"{key}.npy", value)
            arrays[key] = folder / f"{key}.npy"
        _npy_atomic(folder / "mask.npy", mask)
        arrays["mask"] = folder / "mask.npy"
        cached = {"scene_id": episode["scene_id"], "seed": episode["seed"], "n": n,
                  "source_episode_index": index, "included_count": int(mask.sum()),
                  "source_array_sha256": episode.get("hashes", {}),
                  **{key: str(path.relative_to(output_dir)) for key, path in arrays.items()},
                  "hashes": {key: sha256(path) for key, path in arrays.items()}}
        manifest["episodes"].append(cached)
        manifest["n"] += n
        manifest["included_count"] += int(mask.sum())
        _json_atomic(manifest_path, manifest)
        progress_path.unlink(missing_ok=True)
    if len(manifest["episodes"]) == len(source["episodes"]):
        manifest["status"] = "complete"
        _json_atomic(manifest_path, manifest)
    return manifest_path


def validate_feature_cache(path, *, check_hashes=True, require_complete=True):
    path = Path(path).resolve()
    value = json.loads(path.read_text())
    expected = {"schema_version": CACHE_SCHEMA, "feature_dim": FEATURE_DIM, "feature_dtype": "float32",
                "context_length": CONTEXT_LENGTH, "sample_hz": SAMPLE_HZ, "state_dim": STATE_DIM}
    if any(value.get(k) != v for k, v in expected.items()):
        raise ValueError("incompatible temporal feature cache contract")
    if value.get("split") not in ("train", "validation") or (require_complete and value.get("status") != "complete"):
        raise ValueError("incomplete feature cache or invalid split")
    if value.get("encode_implementation_sha256") != encoder_implementation_sha256():
        raise ValueError("feature cache encode implementation SHA256 differs from current source")
    if not value.get("parent_checkpoint_sha256") or not value.get("encoder_sha256"):
        raise ValueError("feature cache lacks immutable parent provenance")
    seen, total, included = set(), 0, 0
    specifications = {"features": (np.float32, (FEATURE_DIM,)), "states": (np.float32, (STATE_DIM,)),
                      "targets": (np.float32, (3, 3)), "timestamps": (np.float64, ()), "mask": (np.bool_, ())}
    for episode in value["episodes"]:
        n = episode["n"]
        if n < 1 or episode["scene_id"] in seen:
            raise ValueError("invalid or duplicate cache episode")
        seen.add(episode["scene_id"])
        for key, (dtype, tail) in specifications.items():
            array_path = _path(path.parent, episode[key])
            if check_hashes and sha256(array_path) != episode["hashes"][key]:
                raise ValueError(f"feature cache {key} SHA256 differs")
            array = np.load(array_path, mmap_mode="r", allow_pickle=False)
            if array.dtype != dtype or array.shape != (n, *tail):
                raise ValueError(f"invalid cache {key} shape or dtype")
            if key == "timestamps" and not np.allclose(array, np.arange(n) / SAMPLE_HZ, rtol=0., atol=1e-8):
                raise ValueError("sequence timestamps must be consecutive 10 Hz")
            if key != "mask" and not np.isfinite(array).all():
                raise ValueError(f"nonfinite cache {key}")
            if key == "mask" and int(array.sum()) != episode["included_count"]:
                raise ValueError("cache mask count differs")
        total += n
        included += episode["included_count"]
    if value["n"] != total or value["included_count"] != included:
        raise ValueError("cache totals differ")
    return value


def _paths(paths):
    return [Path(paths)] if isinstance(paths, (str, Path)) else [Path(path) for path in paths]


def validate_cache_splits(train_paths, val_paths, *, check_hashes=True):
    pairs = [[validate_feature_cache(p, check_hashes=check_hashes) for p in _paths(paths)]
             for paths in (train_paths, val_paths)]
    all_manifests = pairs[0] + pairs[1]
    if not pairs[0] or not pairs[1]:
        raise ValueError("both training and validation caches are required")
    for key in ("parent_checkpoint_sha256", "encoder_sha256", "encode_implementation_sha256", "source_contract_hash", "source_environment_metadata"):
        if any(m.get(key) != all_manifests[0].get(key) for m in all_manifests):
            raise ValueError(f"feature cache {key} differs")
    for split, manifests in zip(("train", "validation"), pairs):
        if any(m["split"] != split for m in manifests):
            raise ValueError("feature cache split differs")
    for key in ("scene_id", "seed"):
        seen = set()
        for manifest in all_manifests:
            identities = [episode[key] for episode in manifest["episodes"]]
            if len(set(identities)) != len(identities) or seen.intersection(identities):
                raise ValueError(f"feature cache scene/seed overlap: {key}")
            seen.update(identities)
    return tuple(pairs)


def estimate_cache_bytes(paths):
    """Resident payload and endpoint/episode-index arrays, before allocation."""
    manifests = [validate_feature_cache(p, check_hashes=False) for p in _paths(paths)]
    return sum(m["n"] * (FEATURE_DIM * 4 + STATE_DIM * 4 + 9 * 4 + 8 + 1)
               + m["included_count"] * 24 for m in manifests)


class TemporalSequenceDataset:
    def __init__(self, cache_paths, *, split=None, resident=False, max_ram_gib=None, check_hashes=True,
                 max_cached_episodes=16, progress_callback=None):
        if not isinstance(max_cached_episodes, int) or max_cached_episodes < 1:
            raise ValueError("max_cached_episodes must be positive")
        self._resident = resident
        self._mapped = OrderedDict()
        self._max_cached_episodes = max_cached_episodes
        self.paths = [path.resolve() for path in _paths(cache_paths)]
        self.cache_manifests = [validate_feature_cache(path, check_hashes=check_hashes) for path in self.paths]
        if not self.paths:
            raise ValueError("at least one temporal cache is required")
        self.split = split or self.cache_manifests[0]["split"]
        if any(m["split"] != self.split for m in self.cache_manifests):
            raise ValueError("dataset cache splits differ")
        for key in ("parent_checkpoint_sha256", "encoder_sha256", "encode_implementation_sha256", "source_contract_hash", "source_environment_metadata"):
            if any(m.get(key) != self.cache_manifests[0].get(key) for m in self.cache_manifests):
                raise ValueError(f"dataset cache {key} differs")
        self.source_names = [m["source_name"] for m in self.cache_manifests]
        if len(set(self.source_names)) != len(self.source_names):
            raise ValueError("duplicate temporal source names")
        self.manifest_hash = hashlib.sha256(json.dumps([sha256(p) for p in self.paths]).encode()).hexdigest()
        self.resident_bytes = estimate_cache_bytes(self.paths) if resident else 0
        if resident and (max_ram_gib is None or not math.isfinite(max_ram_gib) or max_ram_gib <= 0):
            raise ValueError("resident cache loading requires explicit positive max_ram_gib")
        if resident and self.resident_bytes > max_ram_gib * 1024**3:
            raise MemoryError(f"temporal caches need {self.resident_bytes} bytes; exceeds RAM budget")
        self.episodes, self._arrays, endpoints = [], [], []
        self.scene_ids, seeds = set(), set()
        endpoint_offset = 0
        for source_index, (path, manifest) in enumerate(zip(self.paths, self.cache_manifests)):
            for episode in manifest["episodes"]:
                if progress_callback:
                    progress_callback({"source_name": manifest["source_name"], "loaded_rows": sum(e["n"] for e in self.episodes),
                                       "resident_bytes": self.resident_bytes})
                if episode["scene_id"] in self.scene_ids or episode["seed"] in seeds:
                    raise ValueError("duplicate temporal source scene/seed")
                self.scene_ids.add(episode["scene_id"])
                seeds.add(episode["seed"])
                array_paths = {key: _path(path.parent, episode[key])
                               for key in ("features", "states", "targets", "timestamps", "mask")}
                arrays = {key: np.load(array_path, allow_pickle=False) for key, array_path in array_paths.items()} if resident else None
                mask = arrays["mask"] if resident else np.load(array_paths["mask"], allow_pickle=False)
                rows = np.flatnonzero(mask)
                count = len(rows)
                endpoint_indices = np.arange(endpoint_offset, endpoint_offset + count, dtype=np.int64)
                endpoint_offset += count
                endpoints.append(np.column_stack((np.full(count, len(self.episodes), dtype=np.int64), rows)))
                self.episodes.append({**episode, "source_name": manifest["source_name"], "source_index": source_index,
                                      "endpoint_indices": endpoint_indices})
                self._arrays.append(arrays if resident else array_paths)
                if progress_callback:
                    progress_callback({"source_name": manifest["source_name"], "loaded_rows": sum(e["n"] for e in self.episodes),
                                       "resident_bytes": self.resident_bytes})
        self.endpoints = np.concatenate(endpoints) if endpoints else np.empty((0, 2), dtype=np.int64)
        self.endpoints.flags.writeable = False
        if not len(self):
            raise ValueError("audit leaves no valid sequence endpoints")

    def __len__(self):
        return len(self.endpoints)

    def _episode_arrays(self, index):
        if self._resident:
            return self._arrays[index]
        if index not in self._mapped:
            self._mapped[index] = {key: np.load(path, mmap_mode="r", allow_pickle=False)
                                   for key, path in self._arrays[index].items()}
            while len(self._mapped) > self._max_cached_episodes:
                self._mapped.popitem(last=False)
        self._mapped.move_to_end(index)
        return self._mapped[index]

    def batch(self, indices):
        indices = np.asarray(list(indices), dtype=np.int64)
        if indices.ndim != 1 or not len(indices) or (indices < 0).any() or (indices >= len(self)).any():
            raise IndexError("batch indices outside temporal dataset")
        features = np.zeros((len(indices), CONTEXT_LENGTH, FEATURE_DIM), dtype=np.float32)
        states = np.zeros((len(indices), CONTEXT_LENGTH, STATE_DIM), dtype=np.float32)
        lengths = np.empty(len(indices), dtype=np.int64)
        targets = np.empty((len(indices), 3, 3), dtype=np.float32)
        for position, (episode_index, row) in enumerate(self.endpoints[indices]):
            arrays = self._episode_arrays(int(episode_index))
            start = max(0, int(row) + 1 - CONTEXT_LENGTH)
            length = int(row) - start + 1
            features[position, :length] = arrays["features"][start:row + 1]
            states[position, :length] = arrays["states"][start:row + 1]
            lengths[position] = length
            targets[position] = arrays["targets"][row]
        return features, states, lengths, targets

    def __getitem__(self, index):
        if index < 0:
            index += len(self)
        return tuple(array[0] for array in self.batch([index]))

    def epoch_order(self, seed, num_samples=None, source_weights=None, episode_balanced=True):
        """Exact source quotas; equal episode quotas prevent long-rollout bias."""
        count = len(self) if num_samples is None else int(num_samples)
        if count < 1:
            raise ValueError("num_samples must be positive")
        active_sources = sorted({episode["source_name"] for episode in self.episodes if len(episode["endpoint_indices"])})
        if source_weights is None:
            source_weights = {name: .75 if name.startswith("original_") else .25 for name in active_sources}
        if set(source_weights) != set(active_sources) or any(not math.isfinite(w) or w <= 0 for w in source_weights.values()):
            raise ValueError("source weights must match usable sources and be positive finite numbers")
        weights = np.asarray([source_weights[name] for name in active_sources], dtype=np.float64)
        weights /= weights.sum()
        exact = count * weights
        quotas = np.floor(exact).astype(np.int64)
        quotas[np.argsort(-(exact - quotas), kind="stable")[:count - int(quotas.sum())]] += 1
        rng, selected = np.random.default_rng(seed), []
        for name, quota in zip(active_sources, quotas):
            episodes = [episode for episode in self.episodes if episode["source_name"] == name and len(episode["endpoint_indices"])]
            if not episode_balanced:
                rows = np.concatenate([episode["endpoint_indices"] for episode in episodes])
                cycles, tail = divmod(int(quota), len(rows))
                selected.extend(rng.permutation(rows) for _ in range(cycles))
                if tail:
                    selected.append(rng.permutation(rows)[:tail])
                continue
            order = rng.permutation(len(episodes))
            allocations = np.full(len(episodes), int(quota) // len(episodes), dtype=np.int64)
            allocations[order[:int(quota) % len(episodes)]] += 1
            for episode, allocation in zip(episodes, allocations):
                rows = episode["endpoint_indices"]
                cycles, tail = divmod(int(allocation), len(rows))
                selected.extend(rng.permutation(rows) for _ in range(cycles))
                if tail:
                    selected.append(rng.permutation(rows)[:tail])
        return rng.permutation(np.concatenate(selected)).astype(np.int64, copy=False)
