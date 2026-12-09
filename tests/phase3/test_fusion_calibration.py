import unittest

import numpy as np

from floodsight.data.labels import IGNORE
from floodsight.evaluation.fusion_calibration import shared_validation, select_bias


class FusionCalibrationTest(unittest.TestCase):
    def test_uses_only_validation_events_held_back_by_both_models(self):
        first = {"training_events": ["A"], "validation_events": ["B", "C", "D"]}
        second = {"training_events": ["D"], "validation_events": ["B", "D"]}
        self.assertEqual(shared_validation(first, second, "C"), ["B"])

    def test_validation_adjustment_recovers_supported_flood_and_keeps_ignore(self):
        scores = np.array([[.51, .01, .48], [.1, .1, .8], [.9, .05, .05], [.55, .0, .45]])
        target = np.array([2, 2, 0, IGNORE])
        self.assertEqual(select_bias(scores, target)["bias"], .05)
