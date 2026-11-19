import tempfile
import unittest
from unittest.mock import patch
from pathlib import Path

import torch

from drone_nav.real_slam_cache import EpisodeCache


class CacheTest(unittest.TestCase):
    def test_lossless_budget_order_and_signature(self):
        with tempfile.TemporaryDirectory() as tmp:
            paths = [Path(tmp) / str(i) for i in range(3)]
            for p in paths: p.write_text('x')
            records = [{'path': p, 'signature': (1,), 'n': 2} for p in paths]
            calls = []
            def load(record, *, map_size):
                calls.append(str(record['path']))
                return {'images': torch.tensor([int(record['path'].name)], dtype=torch.uint8),
                        'state': torch.zeros(2), 'actions': torch.ones(2),
                        'maps': torch.arange(2 * 3 * map_size * map_size, dtype=torch.int64).remainder(2).to(torch.uint8).reshape(2, 3, map_size, map_size)}
            cache = EpisodeCache(records, map_size=96, budget_bytes=1000000, loader=load,
                                 signature=lambda _: (1,))
            order = [[records[2]], [records[0]], [records[1]]]
            out = list(cache.iter_batches(order, workers=2, max_pending=2))
            self.assertEqual([int(x[0]['images'][0]) for x in out], [2, 0, 1])
            self.assertLessEqual(cache.cached_bytes, 1000000)
            first = cache.get(records[2]); second = cache.get(records[2])
            self.assertTrue(torch.equal(first['maps'], second['maps']))
            self.assertEqual(calls.count(str(paths[2])), 1)
            with self.assertRaises(ValueError): cache.get({'path': paths[0], 'signature': (2,)})
            with self.assertRaises(ValueError): cache.get({'path': Path(tmp) / 'holdout', 'signature': (1,)})
            with self.assertRaises(ValueError): list(cache.iter_batches([], workers=3, max_pending=2))
            no_cache = EpisodeCache(records, map_size=96, budget_bytes=0, loader=load, signature=lambda _: (1,))
            with patch('drone_nav.real_slam_cache._pack', side_effect=AssertionError('unexpected packing')):
                no_cache.get(records[0])
            self.assertEqual(no_cache.cached_bytes, 0)


if __name__ == '__main__': unittest.main()
