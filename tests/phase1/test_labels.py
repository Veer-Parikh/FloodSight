import unittest

import numpy as np

from floodsight.data.labels import derive


class LabelTest(unittest.TestCase):
    def test_proxy_and_ignore_rules(self):
        hand = np.ma.array([0, 1, 1, 0, -1, 1, 1], mask=[0, 0, 0, 0, 0, 1, 0])
        permanent = np.array([0, 1, 0, 1, 0, 0, 255])
        np.testing.assert_array_equal(derive(hand, permanent), [0, 1, 2, 255, 255, 255, 255])

    def test_rejects_different_shapes(self):
        with self.assertRaises(ValueError):
            derive([0, 1], [1])
