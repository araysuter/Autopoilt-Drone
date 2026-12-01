"""Small, offline regressions for the fixed-input comparison contract."""
import copy
import unittest

from parity import CONTRACT, compare


def trace():
    return dict(contract=CONTRACT, assets={'fixture': 'same'}, mapper_config={'dense': True},
                source_revision='fixture', runtime_id='reference', frames=[
                    dict(timestamp=0., status='initializing', lineage=0, map_sha256='empty',
                         nonzero=0, action=[.1, .1, .1]),
                    dict(timestamp=.05, status='tracked', lineage=0, map_sha256='map-a',
                         nonzero=23, action=[.1, .2, .3])])


class ReplayTests(unittest.TestCase):
    def test_matching_replay(self):
        self.assertTrue(compare(trace(), trace())['qualified'])

    def test_different_frame_bytes_invalidate_experiment(self):
        candidate = trace()
        candidate['assets']['fixture'] = 'different'
        with self.assertRaisesRegex(ValueError, 'assets'):
            compare(trace(), candidate)

    def test_tracking_never_started(self):
        reference = trace()
        reference['frames'] = reference['frames'][:1]
        self.assertFalse(compare(reference, copy.deepcopy(reference))['qualified'])

    def test_drift_is_localized_without_discarding_untracked_frames(self):
        candidate = trace()
        candidate['frames'][0]['action'][2] += .02
        candidate['frames'][1]['map_sha256'] = 'map-b'
        result = compare(trace(), candidate)
        self.assertFalse(result['qualified'])
        self.assertEqual(result['differences']['action'], {'count': 1, 'first_frame': 0})
        self.assertEqual(result['differences']['map_sha256']['first_frame'], 1)


if __name__ == '__main__':
    unittest.main()
