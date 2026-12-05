import unittest

import numpy as np

from floodsight.evaluation.calibration import area_envelope, choose_margin, fit_rule, predict


class CalibrationTest(unittest.TestCase):
    def test_rare_class_recovery_without_validation_flood_loss(self):
        logits = np.array([[4, 0, 0], [2.0, 1.75, 0], [0, 0, 4], [0, 3, 0]])
        labels = np.array([0, 1, 2, 255])
        rule = fit_rule({"control": logits}, labels)
        self.assertEqual(rule["model"], "control")
        self.assertGreater(rule["offsets"][1], 0)
        self.assertEqual(rule["validation"]["classes"][2]["iou"], 1.0)
        self.assertEqual(rule["validation"]["classes"][1]["iou"], 1.0)
        np.testing.assert_array_equal(predict(logits, rule)[0][:3], labels[:3])

    def test_unsupported_class_cannot_gain_an_offset_from_validation(self):
        logits = np.array([[3, 0, 1], [0, 0, 3]])
        labels = np.array([0, 2])
        rule = fit_rule({"control": logits}, labels)
        self.assertEqual(rule["offsets"], [0, 0, 0])

    def test_margin_and_area_envelope_share_one_footprint(self):
        self.assertAlmostEqual(choose_margin(np.array([0.1, 0.2, 0.8, 0.9]), 0.75), 0.2)
        report = area_envelope(
            np.array([2, 1, 0, 2]), np.array([2, 2, 0, 255]),
            np.array([0.9, 0.1, 0.9, 0]), 0.5, np.array([2, 3, 5, 20]),
        )
        self.assertEqual(report["classified_flood_km2"], 2)
        self.assertEqual(report["possible_flood_km2"], 5)
        self.assertEqual(report["labeled_flood_km2"], 5)
        self.assertEqual(report["evaluable_km2"], 10)
        self.assertAlmostEqual(report["retained_pixel_fraction"], 2 / 3)
