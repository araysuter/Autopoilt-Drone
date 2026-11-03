"""Versioned explicit corrective flight plans, independent of simulator state."""
from __future__ import annotations

import json
import math
from pathlib import Path

FLIGHT_PLAN_VERSION = 'planner-flight-plan-v1'
COLLECTION_VERSION = 'planner-collection-v3'


def scene_identity(item):
    value = f"{item['family']}:{item['seed']}"
    if item.get('scene_perturbation'):
        value += ':' + item['scene_perturbation']
    return value


def normalize_plan(value, split, families):
    if isinstance(value, (str, Path)):
        value = json.loads(Path(value).read_text())
    # Round-trip detaches caller mutations and rejects non-JSON metadata.
    value = json.loads(json.dumps(value, allow_nan=False))
    if not isinstance(value, dict) or value.get('version') != FLIGHT_PLAN_VERSION:
        raise ValueError('invalid explicit flight plan version')
    rows = value.get('episodes')
    if not isinstance(rows, list) or not rows:
        raise ValueError('explicit flight plan requires episodes')
    provenance = value.get('provenance', {})
    retired = provenance.get('retired_test_seeds', [])
    if not isinstance(retired, list) or any(type(seed) is not int for seed in retired) or len(set(retired)) != len(retired):
        raise ValueError('invalid retired test seeds')
    digest = provenance.get('retired_test_evaluation_sha256', '')
    if retired and (not isinstance(digest, str) or len(digest) != 64 or any(c not in '0123456789abcdef' for c in digest)):
        raise ValueError('retired test promotion requires evaluation SHA256')
    lower = {'train': 400000, 'validation': 500000, 'test': 600000}[split]
    seen, promoted = set(), set()
    from .scene_suite import scene_perturbation_settings
    for item in rows:
        if not isinstance(item, dict) or type(item.get('seed')) is not int:
            raise ValueError('flight seed must be an integer')
        seed = item['seed']
        if seed in seen:
            raise ValueError('flight plan has duplicate scene seed')
        seen.add(seed)
        if item.get('family') not in families or item.get('mode') not in ('expert', 'corrective'):
            raise ValueError('invalid flight family or mode')
        if not isinstance(item.get('reason'), str) or not item['reason'].strip():
            raise ValueError('every explicit flight requires a selection reason')
        if split != 'train' and item['mode'] != 'expert':
            raise ValueError('validation and test flights must use expert behavior')
        if 'teacher_probability' in item:
            probability = item['teacher_probability']
            if (type(probability) not in (int, float) or not math.isfinite(probability) or
                    not 0 <= probability <= 1 or item['mode'] != 'corrective'):
                raise ValueError('invalid per-flight teacher probability')
        perturbation = item.setdefault('scene_perturbation', None)
        if perturbation is not None:
            scene_perturbation_settings(perturbation)
        if item.get('retired_test', False):
            if (split != 'train' or seed not in retired or not 300000 <= seed < 400000 or
                    item['mode'] != 'corrective' or perturbation is not None or
                    item['reason'] != 'retired_test_failure'):
                raise ValueError('invalid retired test promotion')
            promoted.add(seed)
        elif not lower <= seed < lower + 100000:
            raise ValueError(f'explicit {split} seeds must stay in [{lower}, {lower+100000})')
    if promoted != set(retired):
        raise ValueError('retired test provenance differs from promoted flights')
    return value


def validate_expert_status(labels, status):
    """Never admit nonfinite/unbounded labels even if an expert claims valid."""
    import numpy as np
    labels = np.asarray(labels, dtype=np.float32)
    if labels.shape != (3, 3) or not np.isfinite(labels).all() or (np.abs(labels) > np.array([2., 2., .5]) + 1e-6).any():
        raise ValueError('expert returned invalid waypoint tensor')
    if (not isinstance(status, dict) or type(status.get('valid')) is not bool or
            not isinstance(status.get('reason'), str) or not status['reason']):
        raise ValueError('expert returned invalid validity metadata')
    return labels
