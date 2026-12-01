"""Sensor-direction and residual action contracts used by the simulator experiments."""
import numpy as np
import unittest

from range_control import DIRECTIONS, RANGE, RangeController, blend_residual


def ray_wall(y_min, y_max):
    # An ideal, 0.9 m ahead wall on one side of the opening.
    front = DIRECTIONS[:, 0] > 1e-6
    dist = np.full(360, RANGE)
    dist[front] = np.minimum(RANGE, .9 / DIRECTIONS[front, 0])
    wall_y = dist * DIRECTIONS[:, 1]
    return np.where(front & (wall_y >= y_min) & (wall_y <= y_max), dist, RANGE)


class RangeControlTest(unittest.TestCase):
    def test_mirrored_openings_and_open_space(self):
        controller = RangeController()
        goal, velocity = np.array([7., 0.]), np.zeros(2)
        open_control = controller.action(np.full(360, RANGE), goal, velocity)
        below = controller.action(ray_wall(-2., .35), goal, velocity)
        above = controller.action(ray_wall(-.35, 2.), goal, velocity)
        assert open_control[0] > .8 and abs(open_control[1]) < .001
        assert below[1] > .2 and above[1] < -.2
        assert below[2] == above[2] == 0


    def test_zero_residual_and_bounds(self):
        prior = np.array([[.85, -.95, 0.], [1., -1., 0.]], dtype=np.float32)
        learned = np.array([[.8, -1., .5], [-.2, .1, -.3]], dtype=np.float32)
        np.testing.assert_array_equal(blend_residual(prior, np.zeros_like(prior), .15), prior)
        result = blend_residual(prior, learned, .15)
        assert np.max(np.abs(result - prior)) <= .150001
        assert np.max(abs(result)) <= 1.
        with self.assertRaises(ValueError):
            blend_residual(prior, learned, 1.1)


if __name__ == '__main__':
    unittest.main()
