import unittest

import numpy as np

from floodsight.baselines.water import evaluate, fit, ndwi


class BaselineTest(unittest.TestCase):
    def test_ndwi_converts_unsigned_bands_and_preserves_invalid_pixels(self):
        scores = ndwi(
            np.ma.array([1, 0, 3], dtype=np.uint16, mask=[False, False, True]),
            np.array([3, 0, 1], dtype=np.uint16),
        )
        np.testing.assert_allclose(scores, [-0.5, np.nan, np.nan], equal_nan=True)

    def test_tied_scores_fit_and_shared_holdout_coverage(self):
        fitted = fit(
            [-20, -20, -10, -30], [0.5, 0.5, -0.5, 0.9], [1, 0, 0, 255]
        )
        self.assertEqual(fitted, {"vh_db": -20.0, "ndwi": 0.5})
        result = evaluate(
            fitted, [-30, -15, -25, -20, -12, -35], [0.9, 0.6, np.nan, 0.1, -0.1, 0.8],
            [1, 1, 1, 0, 0, 255],
        )
        self.assertEqual(result["evaluated_pixels"], 4)
        self.assertEqual(result["water_pixels"], 2)
        self.assertAlmostEqual(result["coverage"], 0.8)
        self.assertAlmostEqual(result["iou"]["vh"], 1 / 3)
        self.assertEqual(result["iou"]["ndwi"], 1.0)

    def test_undefined_iou_and_invalid_training(self):
        thresholds = {"vh_db": -20, "ndwi": 0.5}
        self.assertIsNone(evaluate(thresholds, [-10], [-0.1], [0])["iou"]["vh"])
        with self.assertRaisesRegex(ValueError, "water and non-water"):
            fit([-20], [0.5], [1])
        with self.assertRaisesRegex(ValueError, "same shape"):
            evaluate(thresholds, [-10, -20], [-0.1], [0])
