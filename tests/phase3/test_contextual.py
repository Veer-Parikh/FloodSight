import unittest

import numpy as np

from floodsight.evaluation.contextual import box_mean, contextual_features, sample_indices


class ContextualFeatureTest(unittest.TestCase):
    def test_box_mean_ignores_unavailable_neighbors_and_does_not_wrap(self):
        values = np.array([[0., 1., np.nan], [2., 3., 4.]])
        means = box_mean(values, 1)
        self.assertEqual(means[0, 0], 1.5)
        self.assertAlmostEqual(means[0, 2], 8 / 3, places=6)

    def test_feature_vector_uses_local_context_and_preserves_center_mask(self):
        radar = np.full((2, 4, 4), -11., dtype=np.float32)
        optical = np.arange(1, 7, dtype=np.float32)[:, None, None] * np.ones((6, 4, 4), np.float32)
        optical[0, 0, 0] = np.nan
        result = contextual_features(radar, optical)
        self.assertTrue(np.isnan(result[0, 0]).all())
        self.assertTrue(np.isfinite(result[1, 1]).all())
        self.assertAlmostEqual(result[1, 1, 9], -3 / 7)

    def test_training_sampling_retains_a_rare_observation_and_masks_ignored_pixels(self):
        target = np.array([0] * 100 + [1] + [2] * 20 + [255] * 100, dtype=np.uint8)
        sample = sample_indices(target, np.random.default_rng(3), 12)
        self.assertIn(100, sample)
        self.assertTrue((target[sample] != 255).all())
        self.assertEqual(len(sample), len(np.unique(sample)))
