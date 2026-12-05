import unittest

import numpy as np

from floodsight.data.labels import IGNORE
from floodsight.evaluation.precision import fit_operating_point, predict


class PrecisionTest(unittest.TestCase):
    def test_recall_floor_excludes_the_perfect_precision_single_detection(self):
        target = np.array([2, 2, 2, 0, 2, 0, IGNORE])
        scores = np.array([.95, .90, .85, .80, .30, .70, .99])
        rule = fit_operating_point({"reference": scores}, target, .75, .75)
        self.assertEqual(rule["threshold"], .85)
        self.assertEqual(rule["validation"]["precision"], 1)
        self.assertEqual(rule["validation"]["recall"], .75)

    def test_ties_and_ignored_pixels_are_respected(self):
        target = np.array([2, 0, 2, IGNORE])
        scores = np.array([.8, .8, .3, .95])
        rule = fit_operating_point({"reference": scores}, target, .75, .5)
        self.assertFalse(rule["validation_precision_gate"])
        self.assertEqual(rule["validation"]["precision"], 2 / 3)
        baseline = np.array([[.2, .1, .7], [.3, .6, .1]])
        np.testing.assert_array_equal(predict(baseline, np.array([.1, .1]), .5), [0, 1])

    def test_no_validation_flood_returns_reference_argmax(self):
        rule = fit_operating_point({"reference": np.array([.8, .7])}, np.array([0, 1]), .75, .65)
        self.assertIsNone(rule["threshold"])
