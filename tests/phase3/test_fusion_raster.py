import unittest

import numpy as np

from floodsight.data.labels import IGNORE
from floodsight.models.fusion_raster import map_chip


class FixedModel:
    def __init__(self, probabilities):
        self.probabilities = np.asarray(probabilities)

    def predict_proba(self, features):
        if not np.isfinite(features).all():
            raise AssertionError("model received an invalid feature")
        return np.tile(self.probabilities, (len(features), 1))


class FusionRasterTest(unittest.TestCase):
    def test_inference_requires_both_products_and_repeated_history(self):
        radar = np.full((2, 3, 3), -15, dtype=np.float32)
        optical = np.ones((6, 3, 3), dtype=np.float32)
        history = np.ones((7, 3, 3), dtype=np.float32)
        history[6] = 3
        history[6, 0, 0] = 1
        radar[:, 0, 1] = np.nan

        temporal = FixedModel([.5, .1, .4])
        temporal.classes_ = np.arange(3)
        single = (FixedModel([.1, .9]), FixedModel([.95, .05]))
        result = map_chip(temporal, single, radar, optical, history)
        np.testing.assert_array_equal(result[0], [IGNORE, IGNORE, 2])
        np.testing.assert_array_equal(result[1], [2, 2, 2])
