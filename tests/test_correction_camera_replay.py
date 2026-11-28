"""Regression checks for original correction-camera evidence gates."""
import hashlib
from types import SimpleNamespace
from tempfile import TemporaryDirectory
from pathlib import Path
from io import BytesIO
import unittest
from unittest.mock import Mock, patch

import numpy as np
from PIL import Image

from drone_nav.correction_camera_replay import _policy_frames, _spooled_images, _verified_images


class CorrectionCameraReplayTests(unittest.TestCase):
    def evidence(self):
        env = SimpleNamespace(_ticks=0, substeps=12, dt=1/240, client=3, aviary=SimpleNamespace(DRONE_IDS=[7]),
                              raw=np.zeros(20), p=Mock(), slam_frame=np.zeros((448, 448, 3), np.uint8))
        physics = np.zeros((25, 20))
        physics[12, 0] = .02
        physics[24, 0] = .04
        physics[:, 16:20] = np.arange(25)[:, None]
        env.aviary.step = lambda rpm: (physics[int(rpm[0, 0])][None, :],)
        frames = np.zeros((2, 224, 224, 3), np.uint8)
        states = np.zeros((2, 13), np.float32)
        stamps = np.array([0., .05])
        hash_row = np.frombuffer(hashlib.sha256(env.slam_frame.tobytes()).digest(), np.uint8)
        exposures = np.stack([hash_row, hash_row])
        env._camera = Mock()
        env._observation = lambda: dict(timestamp=env._ticks*env.dt, frame_timestamp=env._ticks*env.dt, frame=frames[0])
        return env, iter(frames.copy()), states, stamps, physics, exposures

    def test_jpeg_spool_checks_decoded_digest(self):
        storage = BytesIO()
        image = Image.new('RGB', (448, 448), color=(31, 94, 173))
        image.save(storage, format='JPEG', quality=85)
        size = storage.tell()
        data = storage.getvalue()
        with Image.open(BytesIO(data)) as decoded:
            expected = np.asarray(decoded.convert('RGB'))
        hashes = np.frombuffer(hashlib.sha256(expected.tobytes()).digest(), np.uint8).reshape(1, 32)
        np.testing.assert_array_equal(next(_spooled_images(BytesIO(data), [size], hashes)), expected)
        with self.assertRaisesRegex(ValueError, 'differs'):
            next(_spooled_images(BytesIO(data), [size], hashes ^ 1))

    def test_streamed_frames_preserve_pixels_and_reject_wrong_length(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / 'data.npz'
            frames = np.arange(2 * 224 * 224 * 3, dtype=np.uint8).reshape(2, 224, 224, 3)
            np.savez_compressed(path, frames=frames)
            with _policy_frames(path, 2) as stream:
                for expected, actual in zip(frames, stream, strict=True):
                    np.testing.assert_array_equal(actual, expected)
            with self.assertRaisesRegex(ValueError, 'format'):
                with _policy_frames(path, 3):
                    pass

    @patch('drone_nav.correction_camera_replay.PolicyInertialState')
    def test_divergent_motor_tick_is_rejected_before_next_image(self, imu):
        args = self.evidence()
        imu.return_value.update.return_value = np.zeros(13)
        args[0].aviary.step = lambda rpm: (np.zeros((1, 20)),)
        images = _verified_images(*args)
        next(images)
        with self.assertRaisesRegex(ValueError, 'physics tick 1'):
            next(images)

    @patch('drone_nav.correction_camera_replay.PolicyInertialState')
    def test_replays_recorded_motor_ticks(self, imu):
        args = self.evidence()
        imu.return_value.update.return_value = np.zeros(13)
        self.assertEqual(len(list(_verified_images(*args))), 2)
        self.assertEqual(args[0].raw[0], .04)
        self.assertEqual(args[0]._ticks, 24)
        self.assertEqual(args[0].raw[-1], 24)

    @patch('drone_nav.correction_camera_replay.PolicyInertialState')
    def test_each_sensor_gate_fails_closed(self, imu):
        imu.return_value.update.return_value = np.zeros(13)
        for name in ('exposure', 'frame', 'imu', 'timestamp'):
            with self.subTest(name=name):
                args = self.evidence()
                if name == 'exposure':
                    args[5][1, 0] ^= 1
                elif name == 'frame':
                    archived = list(args[1])
                    archived[1][0, 0, 0] = 1
                    args = (args[0], iter(archived), *args[2:])
                elif name == 'imu':
                    args[2][1, 0] = .01
                else:
                    args[3][1] += .001
                images = _verified_images(*args)
                next(images)
                with self.assertRaisesRegex(ValueError, 'control 1'):
                    next(images)
