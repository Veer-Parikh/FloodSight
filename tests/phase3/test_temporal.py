from datetime import datetime, timezone
import unittest

import numpy as np

from floodsight.data.temporal import Observation, summarize_history


class TemporalHistoryTest(unittest.TestCase):
    def test_uses_jointly_valid_history_and_minimum_repeats(self):
        onset = datetime(2018, 2, 1, tzinfo=timezone.utc)
        observations = [
            Observation("one", onset.replace(month=1, day=10), np.array([[[4., 9.]], [[8., 2.]]])),
            Observation("two", onset.replace(month=1, day=20), np.array([[[2., np.nan]], [[6., 1.]]])),
        ]
        median, support = summarize_history(observations, onset)
        np.testing.assert_array_equal(support, [[2, 1]])
        np.testing.assert_allclose(median, [[[3., np.nan]], [[7., np.nan]]], equal_nan=True)

    def test_rejects_event_time_or_duplicate_or_naive_observation(self):
        onset = datetime(2018, 2, 1, tzinfo=timezone.utc)
        image = np.ones((2, 1, 1))
        sometime = onset.replace(month=1)
        for records in (
            [Observation("one", onset, image)],
            [Observation("one", sometime, image), Observation("one", sometime, image)],
            [Observation("one", sometime.replace(tzinfo=None), image)],
            [Observation("one", sometime, image), Observation("slice", sometime.replace(hour=1), image)],
        ):
            with self.assertRaises(ValueError):
                summarize_history(records, onset)
