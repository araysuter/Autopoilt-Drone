import unittest
from time import monotonic
from unittest.mock import Mock, patch

from drone_nav.visual_slam import StellaVisualSlam


class BridgeBackpressureTests(unittest.TestCase):
    def setUp(self):
        self.bridge = object.__new__(StellaVisualSlam)
        self.bridge._process = Mock()

    def test_partial_frame_write_resumes_at_first_unsent_byte(self):
        with patch("drone_nav.visual_slam.select", return_value=([], [1], [])), \
             patch("drone_nav.visual_slam.os.write", side_effect=[2, BlockingIOError(), 2]) as write:
            self.bridge._write(b"abcd", monotonic() + 5)
        self.assertEqual([bytes(call.args[1]) for call in write.call_args_list],
                         [b"abcd", b"cd", b"cd"])

    def test_read_waits_again_after_a_transient_empty_pipe(self):
        with patch("drone_nav.visual_slam.select", return_value=([1], [], [])), \
             patch("drone_nav.visual_slam.os.read", side_effect=[b"ab", BlockingIOError(), b"cd"]):
            self.assertEqual(self.bridge._read(4, monotonic() + 5), b"abcd")

    def test_eagain_does_not_extend_a_frame_deadline(self):
        with patch("drone_nav.visual_slam.select", return_value=([], [1], [])), \
             patch("drone_nav.visual_slam.os.write", side_effect=BlockingIOError()), \
             patch("drone_nav.visual_slam.monotonic", side_effect=[1., 3.]):
            with self.assertRaises(TimeoutError):
                self.bridge._write(b"abcd", 2.)
