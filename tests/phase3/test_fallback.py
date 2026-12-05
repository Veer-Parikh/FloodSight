import unittest

import numpy as np

from floodsight.evaluation.fallback import state_probabilities, relative_features


class FallbackTest(unittest.TestCase):
    def test_hierarchical_multiplication_preserves_total_mass_and_class_order(self):
        scores = state_probabilities(np.array([0., .8, 1.]), np.array([1., .25, 1.]))
        np.testing.assert_allclose(scores, [[1, 0, 0], [.2, .2, .6], [0, 1, 0]])
        np.testing.assert_allclose(scores.sum(axis=1), 1)

    def test_relative_features_keep_mask_and_set_constant_band_contrast_to_zero(self):
        radar = np.ones((2, 3, 3), dtype=np.float32)
        optical = np.ones((6, 3, 3), dtype=np.float32)
        optical[0, 0, 0] = np.nan
        features = relative_features(radar, optical)
        self.assertTrue(np.isnan(features[0, 0]).all())
        self.assertTrue(np.isfinite(features[1, 1]).all())
        self.assertEqual(features[1, 1, -1], 0)
