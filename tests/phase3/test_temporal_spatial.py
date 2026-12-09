import unittest

import numpy as np

from floodsight.data.labels import IGNORE
from floodsight.evaluation.area import Grid
from floodsight.evaluation.temporal_spatial import spatial_footprints, spatial_predictions


class TemporalSpatialTest(unittest.TestCase):
    def test_previously_scored_overlap_takes_priority_over_other_chip(self):
        left = Grid("EPSG:4326", (1, 0, 0, 0, -1, 2), 3, 2)
        right = Grid("EPSG:4326", (1, 0, 2, 0, -1, 2), 3, 2)
        target = np.zeros((2, 3), dtype=np.uint8)
        target[0, 1] = IGNORE
        in_window = np.zeros_like(target, dtype=bool)
        in_window[1, 0] = True

        windows, remaining = spatial_footprints(
            [(left, target), (right, target)], in_window
        )

        self.assertEqual([int(mask.sum()) for mask in windows], [1, 1])
        self.assertEqual([int(mask.sum()) for mask in remaining], [3, 3])
        self.assertFalse(remaining[0][1, 2])
        self.assertFalse(remaining[1][0, 0])
        self.assertFalse(remaining[0][0, 1])

    def test_blend_uses_raw_challenger_scores_without_its_threshold(self):
        history = np.array([[.8, .1, .1], [.8, .1, .1]])
        static = np.array([[.7, .2, .1], [.7, .2, .1]])
        selected = np.array([[.4, .2, .4], [.05, .05, .9]])

        predictions = spatial_predictions(history, static, selected, .3)

        np.testing.assert_array_equal(predictions["selected"], [2, 2])
        np.testing.assert_array_equal(predictions["equal_mean"], [0, 0])
        np.testing.assert_array_equal(predictions["challenger_mean"], [0, 2])
