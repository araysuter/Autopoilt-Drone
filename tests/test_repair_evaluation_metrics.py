import unittest

from drone_nav.recovery96_evaluation import evaluation_plan, OUTCOME_POINTS
from drone_nav.repair_evaluation_metrics import FULL60_REGISTRATION, compare_flights, selection_metrics


def evaluation(overrides=None):
    """Flies timeouts unless overridden by index in the registered plan."""
    plan = evaluation_plan('full')
    rows = [{**case, 'status': (overrides or {}).get(i, 'timeout')} for i, case in enumerate(plan)]
    scenario_weight = {'baseline': .7, 'near-goal-overshoot': .15, 'cross-track-late-correction': .15}
    score = sum(scenario_weight[row['scenario']] * OUTCOME_POINTS[row['status']] / 20 for row in rows)
    return dict(flights=rows, score_percent=100 * score, checkpoint_sha256='e' * 64, epoch=45,
                registration=FULL60_REGISTRATION, teacher_used=False, simulator_only=True,
                suite='full', split='development', registered_plan=plan, complete=True, outcome_points=OUTCOME_POINTS)


class RepairEvaluationMetricsTest(unittest.TestCase):
    def test_eliminating_baseline_exit_beats_historical_reward_for_exit(self):
        parent = evaluation({0: 'exit'})
        candidate = evaluation()
        delta = compare_flights(parent, candidate)
        self.assertGreater(parent['score_percent'], candidate['score_percent'])
        self.assertTrue(delta['candidate_ranks_higher'])
        self.assertEqual(delta['candidate']['selection_key'], [0, 0, 0, 0])
        self.assertEqual(delta['paired_by_scenario']['baseline']['became_safe'], 1)
        self.assertEqual(delta['changed_flights'], [
            dict(episode_id='development-00-baseline', before='exit', after='timeout')])
        self.assertFalse(compare_flights(candidate, candidate)['candidate_ranks_higher'])

    def test_baseline_success_has_priority_over_recovery_success_and_works_in_any_order(self):
        parent = evaluation({1: 'success', 2: 'success'})
        candidate = evaluation({0: 'success', 1: 'collision'})
        candidate['flights'].reverse()
        delta = compare_flights(parent, candidate)
        self.assertTrue(delta['candidate_ranks_higher'])
        self.assertEqual(delta['candidate']['selection_key'], [1, 0, 1, -1])
        self.assertEqual(delta['paired_by_scenario']['baseline']['gained_success'], 1)
        self.assertEqual(delta['paired_by_scenario']['near-goal-overshoot']['lost_success'], 1)
        self.assertEqual(delta['paired_by_scenario']['near-goal-overshoot']['became_unsafe'], 1)

    def test_rejects_incomplete_noncomparable_and_inconsistent_artifacts(self):
        for changes in ({'complete': False}, {'teacher_used': True}, {'score_percent': 99},
                        {'registered_plan': []}, {'checkpoint_sha256': 'unknown'}):
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                selection_metrics({**evaluation(), **changes})
        wrong = evaluation()
        wrong['flights'][-1] = wrong['flights'][0]
        with self.assertRaisesRegex(ValueError, 'duplicated'):
            selection_metrics(wrong)
        with self.assertRaisesRegex(ValueError, 'slam_size'):
            compare_flights({**evaluation(), 'slam_size': 448}, {**evaluation(), 'slam_size': 640})
