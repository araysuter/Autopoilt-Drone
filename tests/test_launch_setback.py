"""Versioned simulator launch adaptation preserves human review and recovery conditions."""
import copy
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'experiments/reward100k'))
from launch_setback import CONTRACT, CLEARANCE_M, _backward_distances, _blocked, _derive, historical_route


class LaunchSetbackTest(unittest.TestCase):
    def test_approach_round_trip_with_recorded_state(self):
        points = [[1., 0.], [4., 1.], [19., 0.]]
        source = dict(start=points[0], scenario='baseline', approved_path=points,
                      review=dict(points=copy.deepcopy(points), revision=3),
                      initialScenario=dict(label='baseline', position_world_xyz=[1., 0., .97],
                                           yaw=.1, velocity_world_xyz=[0., 0., 0.],
                                           angular_velocity_world_xyz=[0., 0., 0.]))
        original = copy.deepcopy(source)
        change = dict(contract=CONTRACT, old_start=points[0], new_start=[.5, -.05], setback_m=.50)
        new = _derive(source, change)
        self.assertEqual(new['approved_path'][1:], original['review']['points'])
        self.assertEqual(new['initialScenario']['position_world_xyz'], [.5, -.05, .97])
        self.assertEqual(new['review'], original['review'])
        self.assertEqual(source, original)
        self.assertEqual(historical_route(new), original)
        new['approved_path'] = list(reversed(new['approved_path']))
        with self.assertRaises(ValueError):
            historical_route(new)

    def test_retains_recovery_and_rejects_unreviewed_connection(self):
        route = dict(scenario='near-goal-overshoot', start=[17, 0])
        self.assertIs(_derive(route, None), route)
        self.assertIs(historical_route(route), route)
        with self.assertRaises(ValueError):
            _derive(route, dict(setback_m=.50))
        r = dict(scenario='baseline', start=[1, 0], approved_path=[[1, 0], [19, 0]],
                 review=dict(points=[[1, 0], [19, 0]]))
        with self.assertRaises(ValueError):
            _derive(r, dict(setback_m=.50,old_start=[2, 0],new_start=[.5, 0]))

    def test_limits_in_all_heading_directions(self):
        bounds = [0, 20, -7, 7]
        for point, yaw in (([1., 0.], 0.), ([19., 0.], np.pi), ([1., -6.], np.pi/2),
                           ([1., 6.], -np.pi/2), ([1., -6.], np.pi/4)):
            choices = _backward_distances(np.array(point), yaw, bounds, CLEARANCE_M)
            self.assertGreater(len(choices), 0)
            np.testing.assert_equal(sorted(set(d for d, _ in choices)), [d for d, _ in choices])
            for distance, xy in choices:
                self.assertGreater(min(xy[0], 20-xy[0], xy[1]+7, 7-xy[1]), CLEARANCE_M)
                np.testing.assert_allclose(xy-point, -distance*np.array([np.cos(yaw), np.sin(yaw)]), atol=1e-12)
        self.assertEqual(_backward_distances(np.array([.50, 1.]), 0., bounds, CLEARANCE_M), [])
        self.assertFalse(_blocked(dict(central=.49, full=.44)))
        self.assertTrue(_blocked(dict(central=.50, full=.4)))
        self.assertTrue(_blocked(dict(central=.40, full=.45)))
