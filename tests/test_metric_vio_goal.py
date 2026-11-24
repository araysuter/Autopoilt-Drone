import unittest

import numpy as np

from drone_nav.metric_vio_goal import MetricVioGoal, yaw_rotation


def transform(yaw, translation):
    pose = np.eye(4)
    pose[:3, :3] = yaw_rotation(yaw)
    pose[:3, 3] = translation
    return pose


class TestMetricVioGoal(unittest.TestCase):
    def test_offset_camera_heading_and_launch_translation(self):
        cam = transform(.75, [.15, -.03, .1])
        estimator = MetricVioGoal([7., 1., 2.], cam)
        map_from_launch = transform(.9, [4., 2., 7.])
        body = transform(.2, [2., .5, .1])
        estimator.update(1., map_from_launch @ body @ cam, 0, body[:3, 3], .2)
        moved = transform(1.2, [4., .9, .6])
        result = estimator.update(1.05, map_from_launch @ moved @ cam, 0)
        np.testing.assert_allclose(result[:3], yaw_rotation(1.2).T @ [3., .1, 1.4], atol=1e-6)
        self.assertEqual(result[3], 1.)

    def test_loss_and_changed_lineage_require_fresh_anchor(self):
        estimator = MetricVioGoal([1., 0., 0.], np.eye(4))
        estimator.update(0., np.eye(4), 0, np.zeros(3), 0.)
        self.assertEqual(estimator.update(.05, np.eye(4), 1)[3], 0)
        self.assertEqual(estimator.update(.10, np.eye(4), 1, np.ones(3), .1)[3], 1)
        self.assertEqual(estimator.update(.15, None, -1, np.ones(3), .1)[3], 0)
        self.assertEqual(estimator.update(.20, np.eye(4), 1)[3], 0)
