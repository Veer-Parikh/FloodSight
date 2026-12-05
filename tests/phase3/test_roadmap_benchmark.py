import unittest

import numpy as np
import torch

from floodsight.data.labels import IGNORE
from floodsight.evaluation.roadmap_benchmark import optical_missing, shared_target, surface_water_counts
from floodsight.training.dataset import Patch


class RoadmapBenchmarkTest(unittest.TestCase):
    def test_shared_target_keeps_legacy_ignore_and_excludes_undefined_ndwi(self):
        planes = np.array([[[2, 1, 5]], [[1, -1, 2]], [[-10, -14, -19]]])
        patch = Patch("test", 0, 0, planes, np.array([[0, 2, IGNORE]], dtype=np.uint8))
        vh, index, labels = shared_target([patch], ["B3", "B8", "VH"])
        np.testing.assert_array_equal(vh, [-10, -14, -19])
        self.assertTrue(np.isnan(index[1]))
        np.testing.assert_array_equal(labels, [0, IGNORE, IGNORE])

    def test_surface_water_merges_flood_and_permanent_water_and_masks_ignore(self):
        target = np.array([0, 0, 1, 2, IGNORE])
        prediction = np.array([0, 2, 2, 1, 2])
        np.testing.assert_array_equal(surface_water_counts(prediction, target), [[1, 1], [0, 2]])

    def test_missing_optical_only_replaces_selected_normalized_channels(self):
        images = torch.ones(1, 3, 2, 2)
        result = optical_missing(images, [0, 2])
        self.assertTrue(torch.equal(result[:, 1], images[:, 1]))
        self.assertEqual(torch.count_nonzero(result[:, [0, 2]]).item(), 0)
        self.assertTrue(torch.eq(images, 1).all())
