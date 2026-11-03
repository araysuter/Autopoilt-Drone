"""Immutable mixed dataset views and deterministic source-balanced epoch plans."""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
import numpy as np

PLAN_SCHEMA = "planner-dataset-plan-v1"


def load_plan(path):
    path = Path(path).resolve()
    value = json.loads(path.read_text())
    if value.get("schema") != PLAN_SCHEMA or not value.get("sources"):
        raise ValueError("Invalid planner dataset plan schema or sources")
    names = set()
    sources = []
    for item in value["sources"]:
        name, weight = item.get("name"), item.get("weight")
        if not isinstance(name, str) or not name or name in names:
            raise ValueError("Dataset source names must be unique nonempty strings")
        if not isinstance(weight, (int, float)) or isinstance(weight, bool) or not math.isfinite(weight) or weight <= 0:
            raise ValueError("Dataset source weights must be positive finite numbers")
        names.add(name)
        sources.append({"name": name, "weight": float(weight), **{
            key: (path.parent / item[key]).resolve() for key in ("train_data", "val_data")}})
    if abs(sum(item["weight"] for item in sources) - 1) > 1e-9:
        raise ValueError("Dataset source weights must sum to one")
    return value, sources


def merged_manifest(manifests):
    episodes = [episode for manifest in manifests for episode in manifest["episodes"]]
    return {**manifests[0], "episodes": episodes, "n": sum(e["n"] for e in episodes)}


def validate_sources(sources, validate_pair, *, check_hashes=True):
    pairs = [validate_pair(item["train_data"], item["val_data"], check_hashes=check_hashes) for item in sources]
    for split in (0, 1):
        for key in ("seed", "scene_id"):
            seen = set()
            for pair in pairs:
                identities = {e[key] for e in pair[split]["episodes"]}
                if seen & identities:
                    raise ValueError(f"Mixed dataset duplicate {key} within split")
                seen |= identities
    train, validation = (merged_manifest([pair[split] for pair in pairs]) for split in (0, 1))
    for key in ("seed", "scene_id"):
        if {e[key] for e in train["episodes"]} & {e[key] for e in validation["episodes"]}:
            raise ValueError(f"Mixed training and validation {key} sets overlap")
    for pair in pairs:
        for manifest in pair:
            if (manifest.get("contract_hash") != train.get("contract_hash") or
                    manifest.get("environment_metadata") != train.get("environment_metadata")):
                raise ValueError("Mixed dataset renderer/dynamics contract differs")
    return pairs, train, validation


class MixedPlannerDataset:
    """Concatenate immutable sources; batch only requested rows, preserving order."""
    def __init__(self, datasets, names, weights=None):
        self.datasets, self.names, self.weights = list(datasets), list(names), weights
        self.ends = np.cumsum([len(dataset) for dataset in datasets])
        self.starts = np.r_[0, self.ends[:-1]]
        self.manifest = merged_manifest([dataset.manifest for dataset in datasets])
        self.scene_ids = set().union(*(dataset.scene_ids for dataset in datasets))
        self.manifest_hash = hashlib.sha256(json.dumps([dataset.manifest_hash for dataset in datasets]).encode()).hexdigest()

    @property
    def resident_bytes(self):
        return sum(getattr(dataset, "resident_bytes", 0) for dataset in self.datasets)

    def __len__(self):
        return int(self.ends[-1])

    def batch(self, indices):
        indices = np.asarray(list(indices), dtype=np.int64)
        if indices.ndim != 1 or not len(indices) or (indices < 0).any() or (indices >= len(self)).any():
            raise IndexError("batch indices outside mixed dataset")
        source_ids = np.searchsorted(self.ends, indices, side="right")
        result = None
        for source_id, dataset in enumerate(self.datasets):
            positions = np.flatnonzero(source_ids == source_id)
            if not len(positions):
                continue
            batch = dataset.batch(indices[positions] - self.starts[source_id])
            if result is None:
                result = tuple(np.empty((len(indices), *array.shape[1:]), dtype=array.dtype) for array in batch)
            for destination, array in zip(result, batch):
                destination[positions] = array
        return result

    def epoch_order(self, seed):
        if self.weights is None:
            return np.random.default_rng(seed).permutation(len(self))
        rng = np.random.default_rng(seed)
        exact = np.asarray(self.weights) * len(self)
        counts = np.floor(exact).astype(np.int64)
        remainder = len(self) - int(counts.sum())
        counts[np.argsort(-(exact - counts), kind="stable")[:remainder]] += 1
        orders = []
        for start, dataset, count in zip(self.starts, self.datasets, counts):
            # Repeat independently shuffled complete cycles before a partial cycle.
            cycles, tail = divmod(int(count), len(dataset))
            local = [rng.permutation(len(dataset)) for _ in range(cycles)]
            if tail:
                local.append(rng.permutation(len(dataset))[:tail])
            if local:
                orders.append(np.concatenate(local) + start)
        return rng.permutation(np.concatenate(orders))


def initialization_lineage(checkpoint, checkpoint_path, plan, pairs, sources):
    """Weights-only initialization preserves all prior split reservations."""
    path = Path(checkpoint_path).resolve()
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    def parent_seeds(split):
        values = set(checkpoint.get(f"{split}_scene_seeds", []))
        values.update(checkpoint.get("initialization", {}).get(f"reserved_{split}_scene_seeds", []))
        return values
    previous_train, previous_val, previous_test = (parent_seeds(split) for split in ("train", "validation", "test"))
    previous_test.update(checkpoint.get("reserved_test_scene_seeds", []))
    previous_test.update(plan.get("prior_test_scene_seeds", []))
    fresh_test = set(plan.get("reserved_test_scene_seeds", []))
    retired = set(plan.get("retired_test_scene_seeds", []))
    if not retired <= previous_test:
        raise ValueError("Retired test scenes must belong to declared prior test scenes")
    train = {e["seed"] for pair in pairs for e in pair[0]["episodes"]}
    validation = {e["seed"] for pair in pairs for e in pair[1]["episodes"]}
    if train & previous_val or validation & previous_train:
        raise ValueError("Initialization lineage training/validation seeds overlap prior opposite split")
    if (train | validation) & ((previous_test - retired) | fresh_test) or validation & retired:
        raise ValueError("Initialization lineage overlaps reserved test scenes")
    parent_identity = checkpoint.get("identity", {})
    historical_hashes = [{parent_identity.get("train_manifest_sha256")}, {parent_identity.get("val_manifest_sha256")}]
    for source in parent_identity.get("dataset_plan", {}).get("sources", []):
        for split, manifest_hash in enumerate(source["manifest_sha256"]):
            historical_hashes[split].add(manifest_hash)
    for pair, source in zip(pairs, sources):
        for split, manifest in enumerate(pair):
            historical = hashlib.sha256(Path(source["train_data" if split == 0 else "val_data"]).read_bytes()).hexdigest() in historical_hashes[split]
            correction = manifest.get("corrective_parent_checkpoint_sha256") or manifest.get("collection", {}).get("correction_checkpoint_sha256")
            if correction is not None and correction != digest and not historical:
                raise ValueError("Corrective dataset parent checkpoint SHA256 differs from initialization")
    return {"checkpoint_sha256": digest, "checkpoint_path": str(path),
            "parent_epoch": checkpoint.get("epoch"), "parent_source": checkpoint.get("identity", {}).get("source"),
            "parent_identity": checkpoint.get("identity"), "weights_only": True,
            "reserved_train_scene_seeds": sorted(previous_train | train),
            "reserved_validation_scene_seeds": sorted(previous_val | validation),
            "reserved_test_scene_seeds": sorted((previous_test - retired) | fresh_test),
            "retired_test_scene_seeds": sorted(retired | set(checkpoint.get("initialization", {}).get("retired_test_scene_seeds", [])))}


class ValidExpertDataset:
    """Select labeled rows explicitly; retain failed corrective episodes' valid rows."""
    def __init__(self, dataset):
        self.source_dataset = dataset
        self.manifest_hash = dataset.manifest_hash
        source_manifest = dataset.manifest
        offset, rows, episodes = 0, [], []
        excluded = {}
        for episode in source_manifest["episodes"]:
            n = episode["n"]
            if "expert_valid" in episode:
                mask = np.load(dataset.path.parent / episode["expert_valid"], mmap_mode="r", allow_pickle=False)[:n]
                if mask.dtype != np.bool_ or mask.shape != (n,):
                    raise ValueError("Expert validity mask must be bool[n]")
                local = np.flatnonzero(mask)
            else:
                local = np.arange(n, dtype=np.int64)
            rows.append(local + offset)
            if len(local):
                episodes.append({**episode, "n": int(len(local))})
            if len(local) != n:
                excluded[episode["scene_id"]] = n - int(len(local))
            offset += n
        self.indices = np.concatenate(rows).astype(np.int64, copy=False)
        self.indices.flags.writeable = False
        if not len(self.indices):
            raise ValueError("Expert validity filtering leaves no usable samples")
        self.manifest = {**source_manifest, "episodes": episodes, "n": len(self.indices)}
        self.scene_ids = {episode["scene_id"] for episode in episodes}
        self.validity_audit = {"policy": "explicit-expert-valid-v1", "source_samples": offset,
                               "selected_samples": len(self.indices), "excluded_samples": offset - len(self.indices),
                               "excluded_by_scene": excluded,
                               "index_mapping_sha256": hashlib.sha256(memoryview(self.indices)).hexdigest()}

    @property
    def resident_bytes(self):
        return getattr(self.source_dataset, "resident_bytes", 0) + self.indices.nbytes

    def __len__(self):
        return len(self.indices)

    def batch(self, indices):
        indices = np.asarray(list(indices), dtype=np.int64)
        if indices.ndim != 1 or not len(indices) or (indices < 0).any() or (indices >= len(self)).any():
            raise IndexError("batch indices outside valid dataset")
        return self.source_dataset.batch(self.indices[indices])

    def __getitem__(self, index):
        return self.source_dataset[int(self.indices[index])]
