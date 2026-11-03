#!/usr/bin/env python3
"""Create immutable corrective-round plans directly beside Studio datasets."""
from __future__ import annotations
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from drone_nav.collection_plan import normalize_plan
from drone_nav.scene_suite import DIVERSE_FAMILIES

PARENT_VERSION = 'e8876af4739d35c73cc630374b66f13f1bbcf226b96a7470031e33a6d5d534d8'
WEAK_COUNTS = {'diagonal_posts': 72, 'central_islands': 48,
               'cross_streets': 40, 'double_chicane': 48}
PARTIAL = ('alternating_gates', 'wide_slalom', 'offset_corridor',
           'warehouse_aisles', 'dense_forest', 'mixed_columns', 'crate_maze', 'funnel_gates')


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def flight_plans(evaluation, evaluation_sha, checkpoint_sha):
    if (evaluation.get('status') != 'complete' or evaluation.get('modes') != ['normal']
            or evaluation.get('checkpoint_sha256') != checkpoint_sha):
        raise ValueError('Require completed normal evaluation of the selected parent checkpoint')
    failures = [row for row in evaluation['episodes'] if not row['success']]
    if len(failures) != 17 or len(evaluation['episodes']) != 60:
        raise ValueError('This round recipe expects the reviewed 17 failures from 60 flights')
    retired = sorted(row['seed'] for row in failures)
    provenance = {'retired_test_seeds': retired,
                  'retired_test_evaluation_sha256': evaluation_sha,
                  'parent_checkpoint_sha256': checkpoint_sha,
                  'recipe': 'corrective-round-001-v1'}
    train = [{'seed': row['seed'], 'family': row['family'], 'mode': 'corrective',
              'reason': 'retired_test_failure', 'retired_test': True,
              'scene_perturbation': None, 'teacher_probability': 0.}
             for row in sorted(failures, key=lambda row: row['seed'])]
    counts = {**WEAK_COUNTS, **{name: 18 for name in PARTIAL}}
    stronger = [name for name in DIVERSE_FAMILIES if name not in counts]
    counts.update({name: 4 if i < 7 else 3 for i, name in enumerate(stronger)})
    assert sum(counts.values()) == 383
    # Interleave families so partial collection isn't dominated by one layout.
    fresh = 0
    for turn in range(max(counts.values())):
        for family in DIVERSE_FAMILIES:
            if turn >= counts[family]:
                continue
            train.append({'seed': 400000 + fresh, 'family': family, 'mode': 'corrective',
                          'reason': 'weak_family_recovery' if family in WEAK_COUNTS else
                                    ('partial_success_recovery' if family in PARTIAL else 'retention'),
                          'scene_perturbation': None if turn % 4 == 0 else 'corrective-geometry-v1',
                          'teacher_probability': (0., .1, .5)[turn % 3]})
            fresh += 1
    validation = [{'seed': 500000 + turn * 20 + i, 'family': family, 'mode': 'expert',
                   'reason': 'independent_validation',
                   'scene_perturbation': None if turn < 2 else 'corrective-geometry-v1'}
                  for turn in range(4) for i, family in enumerate(DIVERSE_FAMILIES)]
    train_plan = normalize_plan({'version': 'planner-flight-plan-v1',
                                'provenance': provenance, 'episodes': train}, 'train', DIVERSE_FAMILIES)
    val_plan = normalize_plan({'version': 'planner-flight-plan-v1',
                              'provenance': {'recipe': 'corrective-round-001-v1'},
                              'episodes': validation}, 'validation', DIVERSE_FAMILIES)
    return train_plan, val_plan


def write_new(path, value):
    with path.open('x') as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write('\n')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--project-root', type=Path, default=Path.cwd())
    args = parser.parse_args()
    root = args.project_root.resolve()
    parent = root / 'runs/studio-diverse20-001'
    state = json.loads((parent / 'experiment.json').read_text())
    if state.get('status') != 'complete' or state.get('completed_epochs') != 100:
        raise ValueError('Parent training must be complete')
    checkpoint_sha = digest(parent / 'best.pt')
    evaluation = json.loads((parent / 'evaluation.json').read_text())
    train_plan, val_plan = flight_plans(evaluation, digest(parent / 'evaluation.json'), checkpoint_sha)
    output = root / '.runtime/corrective-round-001'
    output.mkdir(parents=True, exist_ok=False)
    write_new(output / 'train-flight-plan.json', train_plan)
    write_new(output / 'validation-flight-plan.json', val_plan)
    retired = train_plan['provenance']['retired_test_seeds']
    heldout = list(range(600000, 600120)) + list(range(600200, 600280))
    mixed = {'schema': 'planner-dataset-plan-v1', 'sources': [
        {'name': 'original', 'weight': .5,
         'train_data': str(root / 'data/diverse20-train-500/manifest.json'),
         'val_data': str(root / 'data/diverse20-validation-100/manifest.json')},
        {'name': 'corrective', 'weight': .5,
         'train_data': str(root / 'data/corrective-round-001-train-400/manifest.json'),
         'val_data': str(root / 'data/corrective-round-001-validation-80/manifest.json')}],
        'prior_test_scene_seeds': sorted(row['seed'] for row in evaluation['episodes']),
        'retired_test_scene_seeds': retired, 'reserved_test_scene_seeds': heldout}
    write_new(output / 'mixed-dataset-plan.json', mixed)
    old_splits = {}
    for split, directory in [('train', 'diverse20-train-500'), ('validation', 'diverse20-validation-100')]:
        manifest = json.loads((root / 'data' / directory / 'manifest.json').read_text())
        old_splits[split] = {'episodes': len(manifest['episodes']), 'rows': manifest['n']}
    lineage = {'schema': 'planner-dataset-lineage-v1',
               'parent_dataset': {'bucket': 'araysuter/Autopoilt-Drone',
                                  'prefix': 'datasets/diverse20-v1/' + PARENT_VERSION,
                                  'manifest_sha256': PARENT_VERSION, 'splits': old_splits},
               'parent_checkpoint_sha256': checkpoint_sha, 'retired_test_seeds': retired}
    write_new(output / 'dataset-lineage.json', lineage)
    print(json.dumps({'plans': str(output), 'training_flights': len(train_plan['episodes']),
                      'validation_flights': len(val_plan['episodes']),
                      'training_families': dict(Counter(row['family'] for row in train_plan['episodes'])),
                      'parent_checkpoint_sha256': checkpoint_sha,
                      'retired_test_scenes': retired, 'fresh_holdout_flights': len(heldout)}, indent=2))


if __name__ == '__main__':
    main()
