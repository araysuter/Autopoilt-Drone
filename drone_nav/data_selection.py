"""Explicit training views over immutable planner datasets.

The underlying dataset, including every resident frame, is retained. Only the
deterministic row-index view changes. Corrective DAgger episodes are never
excluded for unsuccessful outcomes: those states are intentional supervision.
"""
from __future__ import annotations

import hashlib
import numpy as np

SELECTION_VERSION = "exclude-failed-expert-episodes-v1"


class SelectedPlannerDataset:
    """Exclude entire explicitly failed expert episodes without rewriting data.

    Legacy collection manifests omitted collection_mode because they contained
    only expert rollouts. Missing success information is not evidence of failure
    and is retained. Both original and selected metadata remain available.
    """
    def __init__(self, dataset):
        self.source_dataset = dataset
        self.source_manifest = dataset.manifest
        self.manifest_hash = dataset.manifest_hash
        included, excluded = [], []
        source_offset = 0
        kept_rows = 0
        retained_failed_corrective = 0
        ranges = []
        for episode in self.source_manifest["episodes"]:
            mode = episode.get("collection_mode", "expert")
            failed = episode.get("outcome", {}).get("success") is False
            n = episode["n"]
            if mode == "expert" and failed:
                excluded.append({"scene_id": episode["scene_id"], "seed": episode["seed"],
                                 "family": episode["family"], "samples": n, "collection_mode": mode,
                                 "reason": "failed_expert_episode", "outcome": dict(episode.get("outcome", {}))})
            else:
                included.append(episode)
                ranges.append((source_offset, source_offset + n))
                kept_rows += n
                retained_failed_corrective += int(mode == "corrective" and failed)
            source_offset += n
        if source_offset != len(dataset):
            raise ValueError("Source manifest sample counts differ from the underlying dataset")
        if not kept_rows:
            raise ValueError("Failed-expert exclusion leaves no usable samples")
        self._source_indices = np.empty(kept_rows, dtype=np.int64)
        offset = 0
        for start, stop in ranges:
            n = stop - start
            self._source_indices[offset:offset+n] = np.arange(start, stop, dtype=np.int64)
            offset += n
        self._source_indices.flags.writeable = False
        self.manifest = {**self.source_manifest, "episodes": included, "n": kept_rows}
        self.scene_ids = {episode["scene_id"] for episode in included}
        self.selection = {"policy": SELECTION_VERSION, "exclude_failed_experts": True,
                          "source_manifest_sha256": self.manifest_hash,
                          "source_episode_count": len(self.source_manifest["episodes"]),
                          "selected_episode_count": len(included), "excluded_episode_count": len(excluded),
                          "source_sample_count": source_offset, "selected_sample_count": kept_rows,
                          "excluded_sample_count": source_offset - kept_rows,
                          "excluded_scene_ids": [episode["scene_id"] for episode in excluded],
                          "excluded_episodes": excluded,
                          "retained_failed_corrective_episode_count": retained_failed_corrective,
                          "index_mapping_sha256": hashlib.sha256(memoryview(self._source_indices)).hexdigest(),
                          "selection_index_bytes": self._source_indices.nbytes}

    @property
    def resident_bytes(self):
        return getattr(self.source_dataset, "resident_bytes", 0) + self._source_indices.nbytes

    def __len__(self):
        return len(self._source_indices)

    def __getitem__(self, index):
        if not -len(self) <= index < len(self):
            raise IndexError(index)
        return self.source_dataset[int(self._source_indices[index])]

    def batch(self, indices):
        indices = np.asarray(list(indices), dtype=np.int64)
        if indices.ndim != 1 or not len(indices) or (indices < 0).any() or (indices >= len(self)).any():
            raise IndexError("batch indices outside selected dataset")
        source_indices = self._source_indices[indices]
        if hasattr(self.source_dataset, "batch"):
            return self.source_dataset.batch(source_indices)
        samples = [self.source_dataset[int(index)] for index in source_indices]
        return tuple(np.stack([sample[column] for sample in samples]) for column in range(3))


def select_pair(train, validation):
    """Reserve all source seeds against leakage, then verify usable family coverage."""
    for key in ("seed", "scene_id"):
        if {episode[key] for episode in train.manifest["episodes"]} & {
                episode[key] for episode in validation.manifest["episodes"]}:
            raise ValueError(f"Training and validation source {key} sets overlap")
    train_view, validation_view = SelectedPlannerDataset(train), SelectedPlannerDataset(validation)
    if {episode["family"] for episode in train_view.manifest["episodes"]} != {
            episode["family"] for episode in validation_view.manifest["episodes"]}:
        raise ValueError("Failed-expert exclusion leaves different training/validation family coverage")
    return train_view, validation_view
