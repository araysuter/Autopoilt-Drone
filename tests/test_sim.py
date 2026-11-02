"""Integration contracts exercised against the actual Bullet simulator."""
import unittest
import numpy as np

from drone_nav.sim import VisualDroneEnv, STATE_DIM


class SimulatorTests(unittest.TestCase):
    def test_frames_timestamps_determinism_and_visual_disambiguation(self):
        with VisualDroneEnv(max_steps=2) as env:
            first = env.reset(seed=1)
            self.assertEqual(first['frames'].shape, (4, 96, 96, 3))
            self.assertEqual(first['frames'].dtype, np.uint8)
            self.assertEqual(first['state'].shape, (STATE_DIM,))
            np.testing.assert_array_equal(first['frame_times'], np.zeros(4))
            repeated = env.reset(seed=1)
            np.testing.assert_array_equal(first['frames'], repeated['frames'])
            other = env.reset(seed=2)
            np.testing.assert_array_equal(first['state'], other['state'])
            self.assertFalse(np.array_equal(first['frames'], other['frames']))
            obs, _, terminated, truncated, _ = env.step(np.zeros(4))
            self.assertFalse(terminated or truncated)
            self.assertAlmostEqual(obs['timestamp'], .05)
            self.assertEqual(obs['timestamp'], obs['frame_times'][-1])
            self.assertTrue(np.all(np.diff(obs['frame_times']) >= 0))
            _, _, _, truncated, _ = env.step(np.zeros(4))
            self.assertTrue(truncated)
            with self.assertRaises(RuntimeError):
                env.step(np.zeros(4))

    def test_teacher_reaches_goal_on_both_obstacle_sides(self):
        with VisualDroneEnv(initial_position_jitter=.2, initial_yaw_jitter=.15) as env:
            sides = set()
            for seed in range(20):
                env.reset(seed=seed)
                sides.add(env.obstacle_side)
                for _ in range(env.max_steps):
                    _, _, terminated, truncated, info = env.step(env.teacher_action())
                    if terminated or truncated:
                        break
                self.assertTrue(info['success'], info)
                self.assertFalse(info['collision'], info)
            self.assertEqual(sides, {-1, 1})


if __name__ == '__main__':
    unittest.main()
