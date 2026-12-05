import unittest

import numpy as np

from floodsight.evaluation.hybrid import fit_threshold, keep_flood


class HybridTest(unittest.TestCase):
    def test_permanent_override_preserves_every_original_flood_pixel(self):
        original = np.array([2, 0, 1, 0])
        probabilities = np.array([0.99, 0.9, 0.05, 0.2])
        result = keep_flood(original, probabilities, 0.5)
        np.testing.assert_array_equal(result, [2, 1, 1, 0])
        np.testing.assert_array_equal(result == 2, original == 2)

    def test_uses_support_and_prefers_the_conservative_cutoff_on_ties(self):
        original = np.array([0, 0, 2, 0])
        scores = np.array([0.98, 0.1, 0.98, 0.99])
        self.assertIsNone(fit_threshold(original, scores, np.array([0, 0, 2, 255])))
        self.assertEqual(fit_threshold(original, scores, np.array([1, 0, 2, 255])), 0.95)
