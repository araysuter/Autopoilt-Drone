"""Fixed-budget origin quotas over separately verified appearance feature caches.

This view preserves the three supervision labels and aliases resident arrays.
Only the training sampler distinguishes old/new DAgger provenance. The frozen
encoder and causal window construction remain the recovery implementation's.
"""
from __future__ import annotations

import hashlib
import json
import math

import numpy as np

from .recovery_features import RecoverySequenceDataset

ORIGIN_WEIGHTS = {"legacy_anchor": .25, "retention": .25, "old_dagger": .25, "new_dagger": .25}


def origin_quotas(count):
    """Keep the legacy three-way rounding, then give odd DAgger tails to new data."""
    exact = int(count) * np.asarray([.25, .5, .25])
    quotas = np.floor(exact).astype(np.int64)
    quotas[np.argsort(-(exact - quotas), kind="stable")[:int(count) - int(quotas.sum())]] += 1
    anchor, dagger, retention = map(int, quotas)
    return {"legacy_anchor": anchor, "retention": retention,
            "old_dagger": dagger // 2, "new_dagger": dagger - dagger // 2}


class AppearanceSequenceDataset(RecoverySequenceDataset):
    """Compose old and appearance-only datasets without copying feature payloads."""

    def __init__(self, old, appearance, *, split):
        if split not in ("train", "validation") or old.context_length != appearance.context_length:
            raise ValueError("Appearance composition requires equal context and an explicit split")
        expected = {"anchor", "retention", "dagger"} if split == "train" else {"anchor", "dagger"}
        if set(old.source_names) != expected or set(appearance.source_names) != {"dagger"}:
            raise ValueError("Appearance origins require old anchors/DAgger and new DAgger only")
        self.context_length, self.split = old.context_length, split
        self.paths = [*old.paths, *appearance.paths]
        if len(set(self.paths)) != len(self.paths):
            raise ValueError("An appearance cache cannot also belong to the old origin")
        self.cache_manifests = [*old.cache_manifests, *appearance.cache_manifests]
        self.source_names = sorted(expected)
        self.scene_ids = old.scene_ids | appearance.scene_ids
        self.scene_seeds = old.scene_seeds | appearance.scene_seeds
        self.resident_bytes = old.resident_bytes + appearance.resident_bytes
        self.base_epoch_samples = int(old.base_epoch_samples)
        self.epoch_samples = self.base_epoch_samples
        self.retention_overlap_report = getattr(old, "retention_overlap_report", {})
        self.manifest_hash = hashlib.sha256(json.dumps({"old": old.manifest_hash,
            "appearance": appearance.manifest_hash, "origins": ORIGIN_WEIGHTS}, sort_keys=True).encode()).hexdigest()
        self.episodes, self._episode_owners, parts = [], [], []
        offset = 0
        for dataset, new in ((old, False), (appearance, True)):
            episode_offset = len(self.episodes)
            part = dataset.endpoints.copy()
            part[:, 0] += episode_offset
            parts.append(part)
            for index, episode in enumerate(dataset.episodes):
                source = episode["source_name"]
                origin = "new_dagger" if new else "old_dagger" if source == "dagger" else "legacy_anchor" if source == "anchor" else "retention"
                self.episodes.append({**episode, "sampling_origin": origin,
                    **{key: np.asarray(episode[key], np.int64) + offset for key in (
                        "endpoint_indices", "focus_endpoint_indices", "background_endpoint_indices")}})
                self._episode_owners.append((dataset, index))
            offset += len(dataset)
        self.endpoints = np.concatenate(parts)
        self.endpoints.flags.writeable = False
        self.composition_index_bytes = self.endpoints.nbytes + sum(
            e[key].nbytes for e in self.episodes for key in (
                "endpoint_indices", "focus_endpoint_indices", "background_endpoint_indices"))
        self.resident_bytes += self.composition_index_bytes

    def _episode_arrays(self, index):
        dataset, local = self._episode_owners[index]
        return dataset._episode_arrays(local)

    def origin_labels(self, indices):
        indices = self._checked_indices(indices)
        return [self.episodes[int(ep)]["sampling_origin"] for ep in self.endpoints[indices, 0]]

    def epoch_order(self, seed, num_samples=None, source_weights=None, episode_balanced=True, focus_fraction=.5):
        count = self.base_epoch_samples if num_samples is None else int(num_samples)
        if self.split != "train" or count != self.base_epoch_samples or not episode_balanced:
            raise ValueError("Appearance pilot requires the unchanged old base budget and episode balancing")
        if source_weights != {"anchor": .25, "retention": .25, "dagger": .5} or not math.isfinite(focus_fraction) or not 0 <= focus_fraction <= 1:
            raise ValueError("Appearance pilot fixes aggregate supervision quotas at .25/.25/.50")
        names = sorted(ORIGIN_WEIGHTS)
        quotas = origin_quotas(count)
        rng, selected = np.random.default_rng(seed), []

        def take(rows, amount):
            cycles, tail = divmod(int(amount), len(rows))
            selected.extend(rng.permutation(rows) for _ in range(cycles))
            if tail:
                selected.append(rng.permutation(rows)[:tail])

        for name in names:
            quota = quotas[name]
            episodes = [e for e in self.episodes if e["sampling_origin"] == name and len(e["endpoint_indices"])]
            if not episodes:
                raise ValueError(f"Appearance sampler has no usable {name} endpoints")
            allocations = np.full(len(episodes), int(quota) // len(episodes), np.int64)
            allocations[rng.permutation(len(episodes))[:int(quota) % len(episodes)]] += 1
            for episode, amount in zip(episodes, allocations):
                focus, background = episode["focus_endpoint_indices"], episode["background_endpoint_indices"]
                if name in ("old_dagger", "new_dagger") and len(focus) and len(background):
                    focused = int(math.floor(int(amount) * focus_fraction + .5))
                    take(focus, focused)
                    take(background, int(amount) - focused)
                else:
                    take(episode["endpoint_indices"], amount)
        return rng.permutation(np.concatenate(selected)).astype(np.int64, copy=False)
