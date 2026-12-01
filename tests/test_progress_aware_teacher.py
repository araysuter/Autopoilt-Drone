import sys
from pathlib import Path
from types import SimpleNamespace
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'experiments/reward100k'))
from route_teacher import ProgressAwareTeacher
from drone_nav.catalog_collection import CatalogTeacher
from drone_nav.scenes import Obstacle, Scene


class ProgressAwareTeacherTest(unittest.TestCase):
    def setUp(self):
        self.path = np.c_[np.linspace(1., 3., 51), np.zeros(51)]
        scene = Scene(42, (0, 20, -7, 7), (1.,0.), (3.,0.), (), 'test')
        self.env = SimpleNamespace(raw=np.zeros(20), steps=0, scene=scene)
        self.env.raw[:3] = [1., 0., 1.]

    def test_assist_requires_measured_stall_and_clear_segment(self):
        expert = ProgressAwareTeacher(self.env, self.path)
        standard = CatalogTeacher(self.env, self.path)
        for step in range(30):
            self.env.steps = step
            np.testing.assert_array_equal(expert.action(), standard.action())
        self.env.steps = 30
        self.assertGreater(expert.action()[0], 0.)
        self.assertEqual(expert.assisted_steps, 1)
        obstacle = Obstacle('box', 1.18, 0., .01, .5, 2.)
        self.env.scene = Scene(42, (0, 20, -7, 7), (1.,0.), (3.,0.), (obstacle,), 'test')
        np.testing.assert_array_equal(expert.action(), standard.action())
        self.assertEqual(expert.assisted_steps, 1)

    def test_sharp_corner_can_advance_past_the_deadlocked_vertex(self):
        points = np.array([[1., 0.], [1.045, 0.], [1.09, 0.], [1.091, .001],
                           [1.09, .014], [1.09, .05], [1.09, .09], [1.09, .13]])
        path = np.concatenate([points, np.c_[np.full(52,1.09), np.linspace(.17,2.2,52)]])
        env = self.env
        def integrate(teacher_type):
            env.raw[:] = 0.
            env.raw[0] = 1.
            env.steps = 0
            expert = teacher_type(env, path)
            for step in range(200):
                env.steps = step
                command = expert.action()
                env.raw[:2] += .05*.55*command[:2]
            return expert.progress
        self.assertEqual(integrate(CatalogTeacher), 0)
        self.assertGreater(integrate(ProgressAwareTeacher), 4)

    def test_normal_progress_never_triggers_assist(self):
        expert = ProgressAwareTeacher(self.env, self.path)
        standard = CatalogTeacher(self.env, self.path)
        for step, point in enumerate(self.path):
            self.env.steps = step
            self.env.raw[:2] = point
            np.testing.assert_array_equal(expert.action(), standard.action())
        self.env.steps += 150
        np.testing.assert_array_equal(expert.action(), standard.action())
        self.assertEqual(expert.assisted_steps, 0)
