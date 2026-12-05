import unittest

import numpy as np

from floodsight.training.sampling import StratifiedTiles


class StratifiedTilesTest(unittest.TestCase):
    def test_reserves_rare_tiles_and_repeats_only_when_needed(self):
        sampler = StratifiedTiles(np.array([[100, 0, 0], [0, 23, 0], [0, 0, 20], [90, 0, 10]]),
                                  count=12, seed=7)
        first = list(sampler)
        self.assertEqual(len(first), 12)
        self.assertGreaterEqual(first.count(1), 4)
        self.assertGreaterEqual(first.count(2) + first.count(3), 4)
        self.assertEqual(first, list(sampler))
        sampler.epoch = 2
        self.assertNotEqual(first, list(sampler))

    def test_missing_class_returns_its_quota_to_general_pool(self):
        sampler = StratifiedTiles(np.array([[100, 0, 0], [70, 0, 30]]), count=12, seed=9)
        sampled = list(sampler)
        self.assertEqual(len(sampled), 12)
        self.assertGreaterEqual(sampled.count(1), 4)
        self.assertEqual(set(sampled), {0, 1})
