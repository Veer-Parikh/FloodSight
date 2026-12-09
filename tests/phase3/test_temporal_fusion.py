import unittest

import numpy as np

from floodsight.evaluation.temporal_fusion import fusion_predictions


class TemporalFusionTest(unittest.TestCase):
    def test_recovery_requires_support_from_both_models_and_preserves_temporal_calls(self):
        temporal = np.array([[.58, .19, .23], [.65, .20, .15], [.2, .2, .6], [.50, .25, .25]])
        fallback = np.array([[.08, .02, .9], [.08, .02, .9], [.9, .09, .01], [.33, .29, .38]])
        result = fusion_predictions(temporal, fallback, .35)
        np.testing.assert_array_equal(result["recovery"], [2, 0, 2, 0])
        np.testing.assert_array_equal(result["frozen"], [0, 0, 2, 0])
