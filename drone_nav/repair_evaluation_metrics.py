"""Opt-in checkpoint selection for the Stella repair campaign's Full60 flights."""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import re

from .recovery96_evaluation import OUTCOME_POINTS, SCENARIOS, evaluation_plan


SCHEMA = 'stella-full60-repair-selection-v1'
FULL60_REGISTRATION = 'stella-full60-recovery96-task-v1'
UNSAFE = frozenset(('collision', 'exit'))
KEY_FIELDS = ('baseline_successes', 'negative_baseline_unsafe',
              'total_successes', 'negative_total_unsafe')


def _outcomes(result):
    """Only the complete registered autonomous development suite can select weights."""
    plan = evaluation_plan('full')
    if (result.get('complete') is not True or result.get('suite') != 'full'
            or result.get('registration') != FULL60_REGISTRATION
            or result.get('split') != 'development' or result.get('teacher_used') is not False
            or result.get('simulator_only') is not True or result.get('registered_plan') != plan
            or result.get('outcome_points') != OUTCOME_POINTS):
        raise ValueError('Selection requires a complete registered autonomous Stella Full60 evaluation')
    if not re.fullmatch(r'[0-9a-f]{64}', str(result.get('checkpoint_sha256', ''))):
        raise ValueError('Missing Full60 checkpoint digest')
    cases = {case['episode_id']: case for case in plan}
    outcomes = {}
    for row in result['flights']:
        case = cases.get(row.get('episode_id'))
        if (case is None or any(row.get(k) != v for k, v in case.items())
                or row['episode_id'] in outcomes or row.get('status') not in OUTCOME_POINTS):
            raise ValueError('Unknown, mismatched or duplicated Full60 flight')
        outcomes[row['episode_id']] = row['status']
    if outcomes.keys() != cases.keys():
        raise ValueError('Missing Full60 flight')
    return plan, outcomes


def selection_metrics(full60_result):
    """Return JSON-ready counts and a lexicographic key; larger keys rank first.

    Ties preserve the incumbent. Each mission counted as a success must achieve
    the simulator's stopped hold. Collision and exit count equally as unsafe.
    Historical index points are retained for comparison and never break a tie.
    """
    plan, outcomes = _outcomes(full60_result)
    counts = {scenario: dict.fromkeys(OUTCOME_POINTS, 0) for scenario in SCENARIOS}
    for case in plan:
        counts[case['scenario']][outcomes[case['episode_id']]] += 1
    scores = {scenario: sum(n * OUTCOME_POINTS[s] for s, n in group.items()) / sum(group.values())
              for scenario, group in counts.items()}
    baseline, overshoot, cross_track = SCENARIOS
    historical_percent = 100 * (.7 * scores[baseline] + .15 * scores[overshoot] + .15 * scores[cross_track])
    if not math.isclose(full60_result['score_percent'], historical_percent, rel_tol=0, abs_tol=1e-8):
        raise ValueError('Full60 score and recorded outcomes differ')
    total = {status: sum(group[status] for group in counts.values()) for status in OUTCOME_POINTS}
    base = counts[baseline]
    return {
        'schema': SCHEMA, 'epoch': full60_result['epoch'], 'checkpoint_sha256': full60_result['checkpoint_sha256'],
        'historical_score_percent': historical_percent, 'counts_by_scenario': counts, 'counts': total,
        'selection_key_fields': list(KEY_FIELDS),
        'selection_key': [base['success'], -sum(base[s] for s in UNSAFE),
                          total['success'], -sum(total[s] for s in UNSAFE)],
    }


def compare_flights(parent_result, candidate_result):
    """Compare the two policies on exactly the same starts and sensor configuration."""
    parent = selection_metrics(parent_result)
    candidate = selection_metrics(candidate_result)
    for key in ('route_ids', 'mapper_config', 'mapper_realtime_target_fps', 'slam_size', 'engine_identity'):
        if parent_result.get(key) != candidate_result.get(key):
            raise ValueError(f'Paired evaluations differ in {key}')
    before = {row['episode_id']: row['status'] for row in parent_result['flights']}
    by_scenario = {scenario: dict(gained_success=0, lost_success=0, retained_success=0,
                                  became_unsafe=0, became_safe=0) for scenario in SCENARIOS}
    changed = []
    for row in candidate_result['flights']:
        old = before[row['episode_id']]
        new = row['status']
        group = by_scenario[row['scenario']]
        group['gained_success'] += old != 'success' and new == 'success'
        group['lost_success'] += old == 'success' and new != 'success'
        group['retained_success'] += old == new == 'success'
        group['became_unsafe'] += old not in UNSAFE and new in UNSAFE
        group['became_safe'] += old in UNSAFE and new not in UNSAFE
        if old != new:
            changed.append({'episode_id': row['episode_id'], 'before': old, 'after': new})
    return {
        'schema': SCHEMA, 'parent': parent, 'candidate': candidate,
        'candidate_ranks_higher': candidate['selection_key'] > parent['selection_key'],
        'paired_by_scenario': by_scenario, 'changed_flights': changed,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('evaluation', type=Path)
    parser.add_argument('--parent', type=Path, help='Optional matched parent Full60 JSON')
    args = parser.parse_args()
    candidate = json.loads(args.evaluation.read_bytes())
    result = (compare_flights(json.loads(args.parent.read_bytes()), candidate) if args.parent
              else selection_metrics(candidate))
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == '__main__':
    main()
