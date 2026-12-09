import unittest

import numpy as np

from floodsight.data.labels import IGNORE
from floodsight.evaluation.temporal_challenger import choose_policy, fold_events, history_features


class TemporalChallengerTest(unittest.TestCase):
    def test_context_preserves_valid_footprint_and_is_invariant_to_uniform_change_offset(self):
        radar = np.ones((2, 3, 3), dtype=np.float32)
        optical = np.ones((6, 3, 3), dtype=np.float32)
        history = np.ones((4, 3, 3), dtype=np.float32)
        history[:, 0, 0] = np.nan
        result = history_features(radar, optical, history)
        self.assertTrue(np.isnan(result[0, 0]).all())
        self.assertTrue(np.isfinite(result[1, 1]).all())
        self.assertEqual(result[1, 1, -1], 0)
        shifted = history.copy()
        shifted[2:] += 10
        np.testing.assert_allclose(history_features(radar, optical, shifted)[..., -6:], result[..., -6:],
                                   equal_nan=True)

    def test_policy_uses_aligned_inner_events_and_ignores_invalid_pixels(self):
        evidence = {
            "improved": [np.array([[.2, .1, .7], [.7, .1, .2], [.1, .1, .8]]),
                         np.array([[.1, .1, .8], [.9, .05, .05]])],
            "weak": [np.array([[.9, .05, .05], [.1, .1, .8], [.1, .1, .8]]),
                     np.array([[.9, .05, .05], [.1, .1, .8]])],
        }
        rule = choose_policy(evidence, [np.array([2, 0, IGNORE]), np.array([2, 0])])
        self.assertEqual(rule["model"], "improved")
        self.assertIsNone(rule["threshold"])
        self.assertEqual(rule["mean_event_iou"], 1)

    def test_cyclic_split_excludes_the_outer_event_from_both_roles(self):
        train, validation = fold_events(["A", "B", "C", "D", "E"], "E")
        self.assertEqual(validation, ["A", "B"])
        self.assertEqual(train, ["C", "D"])
