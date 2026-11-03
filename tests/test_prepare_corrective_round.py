import importlib.util
from pathlib import Path

import pytest

spec = importlib.util.spec_from_file_location('round_plan', Path(__file__).parents[1] / 'scripts/prepare-corrective-round.py')
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


def reviewed_evaluation():
    failed = {6, 8, 12, 13, 23, 24, 25, 29, 32, 33, 46, 48, 51, 52, 54, 55, 56}
    return {'status': 'complete', 'modes': ['normal'], 'checkpoint_sha256': 'a' * 64,
            'episodes': [{'seed': 300000 + i, 'family': module.DIVERSE_FAMILIES[i % 20],
                          'success': i not in failed} for i in range(60)]}


def test_round_retains_every_failure_separates_splits_and_targets_weak_families():
    original = reviewed_evaluation()
    train, val = module.flight_plans(original, 'b' * 64, 'a' * 64)
    assert len(train['episodes']) == 400 and len(val['episodes']) == 80
    retired = {row['seed'] for row in original['episodes'] if not row['success']}
    promoted = [row for row in train['episodes'] if row.get('retired_test')]
    assert {row['seed'] for row in promoted} == retired
    assert all(row['teacher_probability'] == 0 and row['scene_perturbation'] is None for row in promoted)
    fresh = [row for row in train['episodes'] if not row.get('retired_test')]
    counts = module.Counter(row['family'] for row in fresh)
    assert all(counts[name] == count for name, count in module.WEAK_COUNTS.items())
    assert {row['teacher_probability'] for row in fresh} == {0., .1, .5}
    assert len({row['seed'] for row in train['episodes'] + val['episodes']}) == 480
    assert set(module.Counter(row['family'] for row in val['episodes']).values()) == {4}
    assert all(row['mode'] == 'expert' for row in val['episodes'])


def test_wrong_parent_or_changed_evaluation_requires_review():
    value = reviewed_evaluation()
    with pytest.raises(ValueError, match='selected parent'):
        module.flight_plans(value, 'b' * 64, 'c' * 64)
    value['episodes'][0]['success'] = False
    with pytest.raises(ValueError, match='reviewed 17'):
        module.flight_plans(value, 'b' * 64, 'a' * 64)
