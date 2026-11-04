"""Raw RGB windows over the unchanged, validated recovery sampling recipe.

The existing caches supply immutable identity, endpoint selection, telemetry,
causal actions and supervision. Their image features are NEVER student inputs.
RGB comes from each cache's original raw manifest, including retention aliases
and both appearance adapters. No source arrays or old cache headers are edited.
"""
from __future__ import annotations

from collections import OrderedDict
import hashlib
import json
import math
from pathlib import Path
import zlib

import numpy as np

from .recovery_features import sha256

SCHEMA = "planner-full-finetune-raw-rgb-windows-v1"
IMAGE_SHAPE = (224, 224, 3)
FRAME_BYTES = int(np.prod(IMAGE_SHAPE))
CONTEXT_LENGTH = 128


def _positive_bytes(value, name, *, allow_zero=False):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError(f"{name} must be finite")
    if value < 0 or (value == 0 and not allow_zero):
        raise ValueError(f"{name} must be {'nonnegative' if allow_zero else 'positive'}")
    return int(value)


def _safe_array(root, relative):
    if not isinstance(relative, str) or Path(relative).is_absolute() or ".." in Path(relative).parts:
        raise ValueError("raw RGB array must have a safe relative path")
    original = root / relative
    path = original.resolve()
    if not path.is_relative_to(root.resolve()):
        raise ValueError("raw RGB array leaves its manifest directory")
    if original.is_symlink() or any(p.is_symlink() for p in original.parents if p.is_relative_to(root)):
        raise ValueError("raw RGB array cannot use symlinks")
    return path


def _signature(path):
    stat = path.stat()
    return (stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns)


def _leaf_episode(dataset, index):
    """Follow composition owners and reference-only retention aliases."""
    seen = set()
    while True:
        identity = (id(dataset), int(index))
        if identity in seen:
            raise ValueError("cyclic raw RGB episode ownership")
        seen.add(identity)
        if hasattr(dataset, "_episode_owners"):
            dataset, index = dataset._episode_owners[index]
        elif "retention_source_episode_index" in dataset.episodes[index]:
            index = dataset.episodes[index]["retention_source_episode_index"]
        else:
            return dataset, int(index)


class RawRGBSequenceDataset:
    """Wrap an already validated Recovery/Retention/AppearanceSequenceDataset.

    Build/validate the original recipe and its split ledger first. This wrapper
    preserves its exact endpoint indices and sampler; it does not establish new
    split permissions. Raw manifest SHA256 is always checked. RGB file hashes
    are verified lazily, before the first read of each file, so a tiny pilot
    need not scan all historical RGB. Changed files fail on subsequent reads.

    Default I/O is bounded mmap streaming. Optional lossless per-frame zlib LRU
    caching has an explicit byte cap and is populated only by requested windows.
    The cap accounts compressed payload plus 256 bytes per entry; external
    memory guards must still cover Python metadata, mmap residency and models.
    """

    def __init__(self, recipe, *, max_compressed_ram_gib=0., max_batch_bytes=128 * 1024**2,
                 max_mapped_episodes=4, check_hashes=True):
        from .recovery_features import RecoverySequenceDataset
        if not isinstance(recipe, RecoverySequenceDataset):
            raise TypeError("raw RGB requires an existing validated recovery recipe")
        if recipe.context_length != CONTEXT_LENGTH:
            raise ValueError("full finetuning preserves context128")
        if type(max_mapped_episodes) is not int or max_mapped_episodes < 1:
            raise ValueError("max_mapped_episodes must be positive")
        _positive_bytes(max_compressed_ram_gib, "max_compressed_ram_gib", allow_zero=True)
        # Do not truncate a fractional GiB budget before converting to bytes.
        self.max_compressed_bytes = int(float(max_compressed_ram_gib) * 1024**3)
        self.max_batch_bytes = _positive_bytes(max_batch_bytes, "max_batch_bytes")
        self.recipe, self.check_hashes = recipe, bool(check_hashes)
        self.max_mapped_episodes = max_mapped_episodes
        self._maps, self._compressed = OrderedDict(), OrderedDict()
        self._compressed_bytes, self._verified = 0, {}
        self._raw_json, self._raw_refs, self._raw_by_episode = {}, {}, []
        self._cache_hits = self._cache_misses = 0
        for index, episode in enumerate(recipe.episodes):
            leaf, local = _leaf_episode(recipe, index)
            offset, manifest, cached = 0, None, None
            for candidate in leaf.cache_manifests:
                if local < offset + len(candidate["episodes"]):
                    manifest = candidate
                    cached = candidate["episodes"][local - offset]
                    break
                offset += len(candidate["episodes"])
            if manifest is None:
                raise ValueError("raw RGB episode is absent from validated cache manifests")
            ref = manifest["raw_source_ref"] if manifest["source_name"] == "anchor" else manifest["source_ref"]
            raw_path, raw = self._read_raw(ref)
            if raw.get("split") != recipe.split:
                raise ValueError("raw RGB split differs from the sampling recipe")
            source_index = cached["source_episode_index"]
            if type(source_index) is not int or not 0 <= source_index < len(raw["episodes"]):
                raise ValueError("raw RGB source episode index is invalid")
            source = raw["episodes"][source_index]
            for key in ("scene_id", "seed", "n"):
                if source[key] != cached[key] or source[key] != episode[key]:
                    raise ValueError(f"raw RGB episode {key} differs from the sampling recipe")
            if manifest["source_name"] == "dagger" and source["episode_id"] != cached["episode_id"]:
                raise ValueError("raw RGB DAgger episode identity differs")
            path = _safe_array(raw_path.parent, source["frames"])
            digest = source["hashes"]["frames"]
            if not isinstance(digest, str) or len(digest) != 64 or any(c not in "0123456789abcdef" for c in digest):
                raise ValueError("raw RGB requires a SHA256 identity")
            identity = {"path": str(path), "sha256": digest, "n": source["n"],
                        "raw_manifest_path": str(raw_path), "raw_manifest_sha256": ref["sha256"]}
            previous = self._raw_refs.setdefault(str(path), identity)
            if previous != identity:
                raise ValueError("one raw RGB path has conflicting immutable identities")
            self._raw_by_episode.append(identity)
        self.raw_frame_refs = list(self._raw_refs.values())
        self.manifest_hash = hashlib.sha256(json.dumps({"schema": SCHEMA,
            "recipe": recipe.manifest_hash, "raw_frames": self.raw_frame_refs}, sort_keys=True).encode()).hexdigest()

    def _read_raw(self, ref):
        path = Path(ref["path"])
        if not path.is_absolute():
            raise ValueError("raw manifest reference must be absolute")
        path = path.resolve()
        key = str(path)
        if key not in self._raw_json:
            if sha256(path) != ref["sha256"]:
                raise ValueError("raw RGB manifest SHA256 differs")
            self._raw_json[key] = (ref["sha256"], json.loads(path.read_text()))
        digest, value = self._raw_json[key]
        if digest != ref["sha256"]:
            raise ValueError("conflicting raw RGB manifest references")
        return path, value

    def __getattr__(self, name):
        # Provenance, splits and sampler metadata remain the original recipe's.
        return getattr(self.recipe, name)

    def __len__(self):
        return len(self.recipe)

    def _frames(self, episode):
        ref = self._raw_by_episode[episode]
        path, digest = Path(ref["path"]), ref["sha256"]
        signature = _signature(path)
        if str(path) not in self._verified:
            if self.check_hashes and sha256(path) != digest:
                raise ValueError("raw RGB array SHA256 differs")
            if _signature(path) != signature:
                raise ValueError("raw RGB array changed during verification")
            self._verified[str(path)] = signature
        elif self._verified[str(path)] != signature:
            raise ValueError("raw RGB array changed after verification")
        if str(path) not in self._maps:
            frames = np.load(path, mmap_mode="r", allow_pickle=False)
            if frames.dtype != np.uint8 or frames.ndim != 4 or frames.shape[1:] != IMAGE_SHAPE or frames.shape[0] < ref["n"]:
                raise ValueError("raw RGB must be uint8 [at least n,224,224,3]")
            self._maps[str(path)] = frames
            while len(self._maps) > self.max_mapped_episodes:
                self._maps.popitem(last=False)
        self._maps.move_to_end(str(path))
        return ref, self._maps[str(path)]

    def _copy_window(self, destination, episode, start, end):
        ref, frames = self._frames(episode)
        if self.max_compressed_bytes == 0:
            destination[:] = frames[start:end]
            return
        for dest, row in zip(destination, range(start, end)):
            key = (ref["path"], ref["sha256"], row)
            if key in self._compressed:
                payload = self._compressed[key]
                self._compressed.move_to_end(key)
                dest[:] = np.frombuffer(zlib.decompress(payload), np.uint8).reshape(IMAGE_SHAPE)
                self._cache_hits += 1
            else:
                dest[:] = frames[row]
                self._cache_misses += 1
                payload = zlib.compress(dest.tobytes(), level=1)
                cost = len(payload) + 256
                if cost <= self.max_compressed_bytes:
                    while self._compressed_bytes + cost > self.max_compressed_bytes:
                        _, removed = self._compressed.popitem(last=False)
                        self._compressed_bytes -= len(removed) + 256
                    self._compressed[key] = payload
                    self._compressed_bytes += cost

    def batch(self, indices):
        indices = self.recipe._checked_indices(indices)
        b, t = len(indices), CONTEXT_LENGTH
        allocation = b * (t * (FRAME_BYTES + (13 + 9) * 4) + 8 + 9 * 4)
        if allocation > self.max_batch_bytes:
            raise MemoryError("raw RGB batch exceeds the explicit allocation budget")
        images = np.zeros((b, t, *IMAGE_SHAPE), np.uint8)
        states, actions = np.zeros((b, t, 13), np.float32), np.zeros((b, t, 9), np.float32)
        lengths, targets = np.empty(b, np.int64), np.empty((b, 3, 3), np.float32)
        for position, (episode, row) in enumerate(self.recipe.endpoints[indices]):
            arrays = self.recipe._episode_arrays(int(episode))
            start, length = max(0, int(row) + 1 - t), min(t, int(row) + 1)
            self._copy_window(images[position, :length], int(episode), start, int(row) + 1)
            states[position, :length] = arrays["states"][start:row + 1]
            actions[position, :length] = arrays["actions"][start:row + 1]
            lengths[position], targets[position] = length, arrays["targets"][row]
        return images, states, actions, lengths, targets

    def endpoint_features(self, indices):
        """Original encoder features ONLY for the external frozen target teacher.

        This separate endpoint-only method must never feed the student. It does
        not materialize context feature sequences or modify supervision masks.
        """
        indices = self.recipe._checked_indices(indices)
        features = np.empty((len(indices), 3840), np.float32)
        states = np.empty((len(indices), 13), np.float32)
        for position, (episode, row) in enumerate(self.recipe.endpoints[indices]):
            arrays = self.recipe._episode_arrays(int(episode))
            features[position], states[position] = arrays["features"][row], arrays["states"][row]
        return features, states

    def teacher_features(self, indices):
        """Endpoint-only alias for the separate immutable original teacher."""
        return self.endpoint_features(indices)[0]

    def __getitem__(self, index):
        if index < 0:
            index += len(self)
        return tuple(value[0] for value in self.batch([index]))

    def cache_info(self):
        return {"schema": SCHEMA, "compressed_accounted_bytes": self._compressed_bytes,
                "max_compressed_bytes": self.max_compressed_bytes, "compressed_entries": len(self._compressed),
                "mapped_episodes": len(self._maps), "max_mapped_episodes": self.max_mapped_episodes,
                "verified_rgb_files": len(self._verified), "cache_hits": self._cache_hits,
                "cache_misses": self._cache_misses, "max_batch_bytes": self.max_batch_bytes,
                "student_input": "actual_raw_rgb_uint8_not_cached_features"}

    def close(self):
        self._maps.clear()
        self._compressed.clear()
        self._compressed_bytes = 0
