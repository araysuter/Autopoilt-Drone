import unittest
import numpy as np
from drone_nav.levit_recovery_collection import TRAIN_SEEDS, flight_plan, _episode, _checkpoint_seeds


class FakeEnv:
    max_steps = 4
    def __init__(self):
        self.index = 0
        self.previous = np.zeros(4, dtype=np.float32)
        self.events = []
    def _observation(self):
        state = np.zeros(13, dtype=np.float32)
        state[12] = .6
        return {'frame': np.zeros((224,224,3), dtype=np.uint8), 'state': state,
                'previous_action': self.previous.copy(), 'timestamp': self.index*.05}
    def step(self, action):
        self.events.append(('step', self.index))
        self.previous = np.clip(action*.5, -1, 1).astype(np.float32)
        self.index += 1
        return self._observation(), 0., self.index == 3, False, {
            'applied_action': self.previous.copy(), 'collision': self.index == 3}


class FakeActor:
    def __init__(self, env): self.env, self.resets = env, 0
    def reset(self): self.resets += 1
    def action(self, obs):
        assert set(obs) == {'frame', 'state', 'previous_action', 'timestamp'}
        self.env.events.append(('actor', self.env.index))
        return np.ones(4, dtype=np.float32)*.8


class FakeExpert:
    def __init__(self, env): self.env = env
    def action(self):
        self.env.events.append(('expert', self.env.index))
        if self.env.index == 1:
            raise ValueError('unsafe_origin')
        return np.ones(4, dtype=np.float32)*-.3, {'valid': True, 'reason': 'safe'}


class CollectionTests(unittest.TestCase):
    def test_balanced_fresh_split(self):
        plan = flight_plan(list(range(1100000,1100120))+list(range(1200000,1200030))+list(range(1300000,1300020))+list(range(1400000,1400020)))
        self.assertEqual(len(plan), 40)
        self.assertEqual([row['seed'] for row in plan], list(TRAIN_SEEDS))
        self.assertEqual(len({row['family'] for row in plan}), 20)
        for family in {row['family'] for row in plan}:
            self.assertEqual(sum(row['family'] == family for row in plan), 2)
        with self.assertRaises(ValueError): flight_plan([1500003])

    def test_causal_labels_actual_previous_and_terminal_exclusion(self):
        env = FakeEnv(); actor = FakeActor(env)
        arrays, statuses, outcome = _episode(env, actor, FakeExpert(env), deadline=100, clock=lambda: 0)
        self.assertEqual(env.events, [(kind, i) for i in range(3) for kind in ('expert','actor','step')])
        self.assertEqual(actor.resets, 1)
        self.assertEqual(len(arrays['frames']), 3)
        self.assertEqual(arrays['eligible_for_training'].tolist(), [True,False,True])
        np.testing.assert_array_equal(arrays['previous_actions'][1:], arrays['applied_actions'][:-1])
        self.assertFalse(np.array_equal(arrays['actions'][0], arrays['learner_actions'][0]))
        np.testing.assert_array_equal(arrays['actions'][1], np.zeros(4))
        self.assertTrue(outcome['collision'])
        self.assertTrue(arrays['terminal'][-1])
        self.assertTrue(arrays['altitude_issue'].all())

    def test_deadline_stops_before_label(self):
        env = FakeEnv()
        arrays, _, outcome = _episode(env, FakeActor(env), FakeExpert(env), deadline=0, clock=lambda: 0)
        self.assertEqual(len(arrays['frames']), 0)
        self.assertEqual(env.events, [])
        self.assertTrue(outcome['wall_budget_reached'])

    def test_checkpoint_nested_seed_exclusions(self):
        self.assertEqual(_checkpoint_seeds({'identity': {'validation_scene_seeds': [1500000],
                          'train_scene_seeds': [1100000]}, 'model': {}}), {1500000,1100000})

    def test_optimizer_integer_keys_preserve_nested_seed_exclusions(self):
        checkpoint = {
            'optimizer': {
                'state': {
                    0: {'step': 76, 'exp_avg': [0.1, 0.2]},
                    1: {'metadata': {'TRAIN_SCENE_SEEDS': (1100001, 1100002)}},
                    2: [{'nested': {'validation_scene_seeds': [1200001]}}],
                },
                'param_groups': [{'params': [0, 1, 2], 'lr': 0.0003}],
            },
            'identity': {'evaluation_scene_seeds': {1300001}},
            'unrelated': [999999],
        }
        self.assertEqual(_checkpoint_seeds(checkpoint),
                         {1100001, 1100002, 1200001, 1300001})

    def test_invalid_nonfinite_label_masked_without_dropping_sequence(self):
        env = FakeEnv()
        class Nonfinite:
            def action(self): return np.array([np.nan,0,0,0]), {'valid': True}
        arrays, _, _ = _episode(env, FakeActor(env), Nonfinite(), deadline=100, clock=lambda: 0)
        self.assertEqual(len(arrays['frames']), 3)
        self.assertFalse(arrays['eligible_for_training'].any())
        self.assertTrue(np.isfinite(arrays['actions']).all())

if __name__ == '__main__': unittest.main()
