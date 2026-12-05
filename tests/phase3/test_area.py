import unittest

import numpy as np

from floodsight.evaluation.area import Coverage, Grid, flood_area


class FloodAreaTest(unittest.TestCase):
    def test_uses_latitude_and_common_valid_coverage(self):
        equator = Grid("EPSG:4326", (1, 0, 0, 0, -1, 1), 2, 1)
        high_latitude = Grid("EPSG:4326", (1, 0, 0, 0, -1, 61), 2, 1)
        labels = np.array([[2, 255]])
        prediction = np.array([[0, 2]])
        low = flood_area(equator, labels, prediction)
        high = flood_area(high_latitude, labels, prediction)
        self.assertAlmostEqual(low["labeled_flood_km2"], 12308.464, places=2)
        self.assertEqual(low["predicted_flood_km2"], 0)
        self.assertAlmostEqual(high["labeled_flood_km2"] / low["labeled_flood_km2"], 0.497, places=2)

    def test_overlap_keeps_first_valid_pixel_and_fills_gaps(self):
        first = Grid("EPSG:4326", (1, 0, 0, 0, -1, 2), 3, 2)
        second = Grid("EPSG:4326", (1, 0, 1, 0, -1, 2), 3, 2)
        coverage = Coverage()
        coverage.claim(first, np.array([[1, 1, 0], [1, 1, 1]], dtype=bool))
        valid = coverage.claim(second, np.ones((2, 3), dtype=bool))
        np.testing.assert_array_equal(valid, [[0, 1, 1], [0, 0, 1]])

    def test_rejects_unaligned_overlap_and_unsupported_grid(self):
        first = Grid("EPSG:4326", (1, 0, 0, 0, -1, 2), 2, 2)
        offset = Grid("EPSG:4326", (1, 0, 0.5, 0, -1, 2), 2, 2)
        coverage = Coverage()
        mask = np.ones((2, 2), dtype=bool)
        coverage.claim(first, mask)
        with self.assertRaisesRegex(ValueError, "shared pixel grid"):
            coverage.claim(offset, mask)
        with self.assertRaisesRegex(ValueError, "EPSG:4326"):
            Grid("EPSG:32643", (1, 0, 0, 0, -1, 2), 2, 2)
