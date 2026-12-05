import unittest

import numpy as np

from floodsight.models.temporal_raster import predict_mask


class TemporalInferenceTest(unittest.TestCase):
    def test_unavailable_history_is_left_nodata_without_asking_for_labels(self):
        class AlwaysFlood:
            def predict(self, features):
                return np.full(len(features), 2)

        radar = np.full((7, 2, 2), -10, dtype=np.float32)
        radar[6] = 3
        radar[6, 0, 0] = 1
        optical = np.full((6, 2, 2), 1, dtype=np.float32)
        optical[:, 1, 0] = np.nan
        np.testing.assert_array_equal(predict_mask(AlwaysFlood(), radar, optical), [[255, 2], [255, 2]])
