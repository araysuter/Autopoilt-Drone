import unittest

import numpy as np

from drone_nav.heldout_stella_pose import score
from drone_nav.openvins_goal_qualification import VALIDATION_BASELINES, assess


class HeldoutPoseTests(unittest.TestCase):
    def test_disjoint_calibration_per_map_and_unavailable_frames(self):
        times = np.arange(100)/10
        truth = np.tile(np.eye(4), (100, 1, 1))
        truth[:, 0, 3] = times
        labels = np.repeat([0, -1, 2], [40, 10, 50])
        pos = truth[:, :3, 3].copy()/2
        pos[50:] = truth[50:, :3, 3]/4 + 100
        pos[70:, 1] += .25
        rot = truth[:, :3, :3].copy()
        rot[70:, 0, 0] = rot[70:, 1, 1] = -1.
        pos[labels < 0] = np.nan
        result = score(times, labels, pos, rot, truth)
        self.assertEqual(result['observed_lineage_transitions'], 1)
        self.assertEqual(result['longest_loss_frames'], 10)
        self.assertEqual(result['heldout_scored'], 50)
        one, two = result['lineages']
        self.assertAlmostEqual(one['scale_m_per_unit'], 2)
        self.assertAlmostEqual(two['scale_m_per_unit'], 4)
        self.assertAlmostEqual(two['position_rmse_m'], 1)
        self.assertAlmostEqual(two['orientation_rmse_deg'], 180)

    def test_stationary_prefix_does_not_score_later_motion(self):
        times = np.arange(40)/10
        truth = np.tile(np.eye(4), (40, 1, 1))
        truth[30:, 0, 3] = 1.
        result = score(times, np.zeros(40, dtype=int), truth[:, :3, 3], truth[:, :3, :3], truth)
        self.assertEqual(result['heldout_scored'], 0)
        self.assertIn('displacement', result['lineages'][0]['excluded'])

    def test_openvins_gate_rejects_missing_route_or_inaccurate_terminal(self):
        rows = {route: dict(frames=10, available=10, vio_frames=4, terminal_goal_vector_error_m=.1)
                for route in VALIDATION_BASELINES}
        self.assertTrue(assess(rows)['passed'])
        rows[VALIDATION_BASELINES[0]]['terminal_goal_vector_error_m'] = 1.
        self.assertFalse(assess(rows)['passed'])
        del rows[VALIDATION_BASELINES[1]]
        with self.assertRaises(ValueError):
            assess(rows)

    def test_openvins_features_use_pre_action_observations_and_clear_on_loss(self):
        from drone_nav.openvins_policy_stream import IMU_SLOTS, OpenVinsPolicyStream
        stream = OpenVinsPolicyStream([5., 0, 0], np.eye(4))
        imu = np.full(13, np.nan)
        imu[IMU_SLOTS] = np.arange(8)
        pose = np.eye(4)
        first, valid = stream.update(0., imu, pose, 0, [0., 0., 0.], 0.)
        self.assertTrue(valid)
        np.testing.assert_allclose(first[:3], [5, 0, 0])
        pose[0, 3] = .05
        second, valid = stream.update(.05, imu, pose, 0)
        self.assertTrue(valid)
        np.testing.assert_allclose(second[[8, 13, 14]], [1, 1, 0], atol=1e-5)
        missing, valid = stream.update(.10, imu, None, -1)
        self.assertFalse(valid)
        np.testing.assert_allclose(missing[IMU_SLOTS], imu[IMU_SLOTS])
        np.testing.assert_allclose(missing[[0,1,2,8,12,13,14,15,16,17,18]], 0)
        pose[0, 3] = 50.
        recovered, valid = stream.update(.15, imu, pose, 1, [1., 0., 0.], 0.)
        self.assertTrue(valid)
        np.testing.assert_allclose(recovered[:3], [4, 0, 0])
        np.testing.assert_allclose(recovered[13:], 0)
