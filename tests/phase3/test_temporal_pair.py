from datetime import datetime, timezone
import unittest

import numpy as np

from floodsight.data.temporal import Observation
from floodsight.data.temporal_pair import build_pair, choose_history


class TemporalPairTest(unittest.TestCase):
    def test_paired_features_require_two_earlier_valid_days_and_positive_current(self):
        def obs(day, values):
            return Observation(str(day), datetime(2020, 1, day, tzinfo=timezone.utc),
                               np.array(values, dtype=np.float32).reshape(2, 1, 3))

        baseline = [obs(1, [1, 0, 2, 2, 1, 2]), obs(2, [3, 3, 2, 2, 2, 2])]
        current = obs(4, [4, 1, 0, 1, 2, 2])
        data = build_pair(current, baseline, datetime(2020, 1, 3, tzinfo=timezone.utc))
        np.testing.assert_allclose(data[:6, 0, 0],
                                   10 * np.log10([4, 1, 2, 2, 2, .5]), atol=1e-6)
        self.assertEqual(data[6, 0, 0], 2)
        self.assertTrue(np.isnan(data[:, 0, 1:]).all())

    def test_cross_platform_history_requires_explicit_opt_in(self):
        scenes = [{"item_id": str(day), "datetime": f"2020-01-{day:02d}T00:00:00Z"}
                  for day in (5, 4, 3, 2)]
        metadata = {row["item_id"]: {"platform": "SENTINEL-1B" if index == 0 else "SENTINEL-1A",
                                     "sar:instrument_mode": "IW"} for index, row in enumerate(scenes)}
        self.assertEqual(choose_history(scenes, metadata, "SENTINEL-1B", False), [])
        self.assertEqual(choose_history(scenes, metadata, "SENTINEL-1B", True), scenes[1:])
        metadata["4"]["platform"] = "SENTINEL-1B"
        self.assertEqual(choose_history(scenes, metadata, "SENTINEL-1B", True), scenes[:2])
