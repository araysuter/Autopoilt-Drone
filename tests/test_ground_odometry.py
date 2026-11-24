import numpy as np
import unittest

try:
    from drone_nav.ground_odometry import GroundOdometry
except ModuleNotFoundError as exc:
    if exc.name != 'cv2':
        raise
    raise unittest.SkipTest('OpenCV is required') from exc


def estimator(height=1.):
    return GroundOdometry([[224., 0., 223.5], [0., 224., 223.5], [0., 0., 1.]],
                          -20., [.06, 0., .025], height)


class GroundOdometryTests(unittest.TestCase):
    def test_stationary_exposure_reports_coarse_zero_displacement(self):
        rgb = np.random.default_rng(2).integers(0, 256, (448, 448, 3), dtype=np.uint8)
        tracker = estimator()
        for stamp in (0., .05, .5, .55):
            assert tracker.update(rgb, stamp, [0., 0.])
            np.testing.assert_allclose(tracker.displacement, 0., atol=1e-6)
            assert abs(tracker.yaw) < 1e-6
            assert not tracker.terminal_precision_qualified


    def test_missing_launch_texture_does_not_reanchor_at_unknown_pose(self):
        tracker = estimator()
        blank = np.zeros((448, 448, 3), dtype=np.uint8)
        assert not tracker.update(blank, 0., [0., 0.])
        texture = np.random.default_rng(1).integers(0, 256, blank.shape, dtype=np.uint8)
        assert not tracker.update(texture, .05, [0., 0.])


    def test_invalid_launch_height_and_duplicate_exposure_rejected(self):
        with self.assertRaises(ValueError):
            estimator(float('nan'))
        tracker = estimator()
        blank = np.zeros((448, 448, 3), dtype=np.uint8)
        tracker.update(blank, 0., [0., 0.])
        with self.assertRaises(ValueError):
            tracker.update(blank, 0., [0., 0.])

    def test_plane_warp_recovers_metric_translation_height_and_yaw(self):
        import cv2

        k = np.array([[224., 0., 223.5], [0., 224., 223.5], [0., 0., 1.]])
        pitch = np.deg2rad(-20.)
        camera_axes = np.array([[0., np.sin(pitch), np.cos(pitch)],
                                [-1., 0., 0.], [0., -np.cos(pitch), np.sin(pitch)]])
        yaw = .012
        turn = np.array([[np.cos(yaw), -np.sin(yaw), 0.],
                         [np.sin(yaw), np.cos(yaw), 0.], [0., 0., 1.]])
        lever = np.array([.06, 0., .025])
        launch = np.array([0., 0., 1.])
        displacement = np.array([.025, -.012, .015])

        def floor_projection(body, center):
            camera = center + body @ lever
            return k @ (body @ camera_axes).T @ np.column_stack((np.eye(3)[:, :2], -camera))

        warp = floor_projection(turn, launch + displacement) @ np.linalg.inv(
            floor_projection(np.eye(3), launch))
        rgb = np.random.default_rng(6).integers(0, 256, (448, 448, 3), dtype=np.uint8)
        tracker = estimator()
        self.assertTrue(tracker.update(rgb, 0., [0., 0.]))
        self.assertTrue(tracker.update(cv2.warpPerspective(rgb, warp, (448, 448)), .05, [0., 0.]))
        np.testing.assert_allclose(tracker.displacement, displacement, atol=.003)
        self.assertAlmostEqual(tracker.yaw, yaw, delta=.002)
