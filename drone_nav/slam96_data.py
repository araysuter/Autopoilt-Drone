"""Strict, raw-frame training ingress for the separate remembered-map96 dataset.

Disk maps remain binary uint8. Only the model boundary converts them to float;
no state, frame, or target shifting is performed here.
"""
from pathlib import Path

import numpy as np
import torch

from .slam96_model import MODEL_CONTRACT


def load_episode(path):
    """Validate a causal collection episode and return the existing trainer API."""
    from .slam96_collection import validate_episode_arrays
    with np.load(path, allow_pickle=False) as archive:
        raw = {key: archive[key].copy() for key in archive.files}
    n = validate_episode_arrays(raw)
    if not 1 <= n <= 1200:
        raise ValueError('Map96 training requires 1 to 1200 frames')
    if not raw['terminal'][-1]:
        raise ValueError('Map96 training requires a complete terminal flight')
    return {
        'images': torch.from_numpy(raw['frames']),
        'state': torch.from_numpy(raw['state']).float(),
        'maps': torch.from_numpy(raw['maps']).float(),
        'actions': torch.from_numpy(raw['actions']).float(),
    }


def manifest_records(path, split, seen, guard=lambda: None):
    """Return hash-verified qualified flights; reserve scene groups atomically.

    ``seen`` is shared between train and validation calls. Baseline/disturbed
    flights may share a scene inside a split, never across training/validation.
    The collector validates registration, provenance, metadata, file hashes and
    qualification before training consumes any path.
    """
    from .slam96_collection import validate_manifest, source_identity
    if split not in ('train', 'validation'):
        raise ValueError('Map96 training forbids development datasets')
    path = Path(path)
    if path.is_dir():
        path /= 'manifest.json'
    value = validate_manifest(path, split=split, expected_source_hashes=source_identity())
    if value.get('model_contract', value.get('contract')) != MODEL_CONTRACT:
        raise ValueError('Map96 model contract differs')
    root = path.parent.resolve()
    records = []
    seeds = set()
    for record in value['episodes']:
        guard()
        seed = record['seed']
        if type(seed) is not int or seed in seen:
            raise ValueError('Map96 train/validation scene overlap')
        source = (root / record['directory'] / 'arrays.npz').resolve()
        if not source.is_relative_to(root):
            raise ValueError('Map96 episode path escapes dataset')
        data = load_episode(source)
        frames = len(data['actions'])
        if frames != record['n']:
            raise ValueError('Map96 manifest frame count differs')
        records.append(dict(path=source, frames=frames, seed=seed,
                            sha256=record['files']['arrays.npz']['sha256']))
        seeds.add(seed)
    seen.update(seeds)
    return records
