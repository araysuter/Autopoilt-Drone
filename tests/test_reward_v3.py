import unittest

from experiments.reward100k.reward_v3 import RouteReward


class RewardV3Tests(unittest.TestCase):
    @staticmethod
    def measurements(progress, offset=0., obstacle=.25, edge=.5):
        return dict(progress_m=progress, path_error_m=offset, clearance_m=obstacle, boundary_m=edge)

    def discounted(self, positions, final, gamma=.997):
        reward = RouteReward(route_length_m=20., gamma=gamma, **self.measurements(0.))
        total = {}
        for t, fields in enumerate(positions):
            outcome = final if t == len(positions)-1 else None
            for k, v in reward.step(**fields, dt=.05, travel_m=.025, outcome=outcome).items():
                total[k] = total.get(k, 0.) + gamma**t * v
        return total

    def test_potential_telescopes_even_when_recovering_from_far_outside_path(self):
        direct = [self.measurements(progress) for progress in (1., 2., 3., 5., 8.)]
        detour = [self.measurements(progress, error) for progress, error in
                  ((1., 2.), (2., 4.), (1.9, 3.), (5., 2.), (8., 0.))]
        for outcome in ('success', 'exit', 'collision'):
            a, b = (self.discounted(path, outcome) for path in (direct, detour))
            self.assertAlmostEqual(sum(a.values()), sum(b.values()), places=12)

    def test_truncated_stops_trace_but_bootstraps_live_potential(self):
        fields = self.measurements(11., 2.1)
        step = self.discounted([fields], None)
        timeout = self.discounted([fields], 'timeout')
        self.assertEqual(step, timeout)
        success = self.discounted([fields], 'success')
        failure = self.discounted([fields], 'exit')
        self.assertAlmostEqual(sum(success.values()) - sum(failure.values()), 20.)
        self.assertLess(failure['progress'], step['progress'])
        reward = RouteReward(route_length_m=20., **fields)
        reward.step(**fields, dt=.05, travel_m=.025, outcome='timeout')
        with self.assertRaises(RuntimeError):
            reward.step(**fields, dt=.05, travel_m=.025)

    def test_hover_inside_or_outside_never_pays_a_positive_step(self):
        for error in (0., 1.5, 2., 8.):
            fields = self.measurements(5., error)
            reward = RouteReward(route_length_m=20., **fields)
            terms = reward.step(**fields, dt=.05, travel_m=.025)
            self.assertTrue(all(v <= 0 for v in terms.values()))

    def test_native_clearance_and_boundary_contribute_once_when_both_are_close(self):
        a = self.measurements(5., obstacle=.125, edge=.25)
        reward = RouteReward(route_length_m=20., **a)
        terms = reward.step(**a, dt=.05, travel_m=.025)
        self.assertAlmostEqual(terms['proximity'], -.05 * .05 * .5)
        self.assertLess(terms['boundary'], 0.)
        self.assertLess(terms['clearance'], 0.)

    def test_recovering_earns_positive_direction_signal_and_then_stops(self):
        off = self.measurements(2., 3.)
        safe = self.measurements(2., 0.)
        reward = RouteReward(route_length_m=20., **off)
        self.assertGreater(reward.step(**safe, dt=.05, travel_m=3.)['corridor'], 1.)
        self.assertLess(reward.step(**safe, dt=.05, travel_m=.025)['corridor'], 0.)

    def test_retracing_and_yaw_alone_do_not_farm_discounted_credit(self):
        still = [self.measurements(0.) for _ in range(4)]
        loop = [self.measurements(p) for p in (.01, .03, .02, 0.)]
        self.assertAlmostEqual(sum(self.discounted(loop, None).values()),
                               sum(self.discounted(still, None).values()), places=12)

    def test_projection_jump_is_bounded_both_ways_and_cannot_repeat_in_hover(self):
        start=self.measurements(3., 2.)
        reward=RouteReward(route_length_m=20., **start)
        jump=self.measurements(16.,0.)
        reward.step(**jump,dt=.05,travel_m=.025)
        self.assertAlmostEqual(reward.projected_m,3.+1.25*.025)
        self.assertAlmostEqual(reward.offset_m,1.975)
        for _ in range(10):
            reward.step(**jump,dt=.05,travel_m=0.)
        self.assertAlmostEqual(reward.projected_m,3.+1.25*.025)
        self.assertAlmostEqual(reward.offset_m,1.975)
        reward.step(**self.measurements(0.,12.),dt=.05,travel_m=.025)
        self.assertAlmostEqual(reward.projected_m,3.)
        self.assertAlmostEqual(reward.offset_m,2.)

    def test_moving_back_onto_the_route_relocks_the_filtered_state(self):
        reward=RouteReward(route_length_m=20., **self.measurements(1.,2.))
        for i in range(160):
            reward.step(**self.measurements(2.+i*.01,0.),dt=.05,travel_m=.025)
        self.assertAlmostEqual(reward.projected_m,3.59)
        self.assertAlmostEqual(reward.offset_m,0.)

    def test_nonfinite_inputs_and_unknown_outcomes_are_rejected_without_mutation(self):
        f = self.measurements(0.)
        reward = RouteReward(route_length_m=20., **f)
        with self.assertRaises(ValueError):
            reward.step(**self.measurements(float('nan')), dt=.05, travel_m=.025)
        with self.assertRaises(ValueError):
            reward.step(**self.measurements(3.), dt=.05, travel_m=.025, outcome='typo')
        self.assertEqual(reward.furthest_m, 0.)
        self.assertEqual(reward.step(**f, dt=.05, travel_m=.025), RouteReward(route_length_m=20., **f).step(**f, dt=.05, travel_m=.025))


if __name__ == '__main__':
    unittest.main()
