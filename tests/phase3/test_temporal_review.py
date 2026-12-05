import unittest

import numpy as np

from floodsight.evaluation.temporal_review import change_map


class TemporalReviewTest(unittest.TestCase):
    def test_exposes_both_directions_of_flood_decision_change(self):
        static = np.array([0, 2, 0, 2, 2])
        temporal = np.array([1, 2, 2, 1, 2])
        valid = np.array([True, True, True, True, False])
        np.testing.assert_array_equal(change_map(static, temporal, valid), [0, 1, 2, 3, 255])
