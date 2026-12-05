import unittest

import numpy as np

from floodsight.evaluation.fallback import relative_features
from floodsight.models.fallback_raster import predict_mask


class ConstantModel:
    def __init__(self, positive):
        self.positive = positive

    def predict_proba(self, features):
        if not np.isfinite(features).all():
            raise AssertionError("invalid pixels reached the estimator")
        return np.tile([1 - self.positive, self.positive], (len(features), 1))


class FallbackRasterTest(unittest.TestCase):
    def test_prediction_applies_saved_threshold_and_preserves_nodata(self):
        radar = np.full((2, 3, 3), -12, dtype=np.float32)
        optical = np.ones((6, 3, 3), dtype=np.float32)
        radar[1, 0, 0] = np.nan
        self.assertEqual(np.isnan(relative_features(radar, optical)[..., 0]).sum(), 1)
        models = ConstantModel(.8), ConstantModel(.3)
        result = predict_mask(models, radar, optical, .5)
        self.assertEqual(result[0, 0], 255)
        np.testing.assert_array_equal(result[1], [2, 2, 2])
        np.testing.assert_array_equal(predict_mask(models, radar, optical, .7)[1], [1, 1, 1])
