import unittest

from drone_nav.repair_train_monitor import TRAIN_ROUTES, validate_flight


class TrainMonitorTest(unittest.TestCase):
    def test_each_report_belongs_to_the_registered_training_start(self):
        route = TRAIN_ROUTES[0]
        flight = dict(route_id=route, launch='exact', split='train', status='collision',
                      controls=1, trace=[{'step': 0}])
        validate_flight(flight, route)
        for change in (dict(route_id=TRAIN_ROUTES[1]), dict(split='validation'),
                       dict(launch='jitter'), dict(status='invalid'), dict(controls=2), dict(trace=[])):
            with self.subTest(change=change), self.assertRaises(ValueError):
                validate_flight({**flight, **change}, route)
