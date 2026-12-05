import unittest

from floodsight.evaluation.holdout import select_variants


class HoldoutSelectionTest(unittest.TestCase):
    def test_selects_each_modality_using_validation_only(self):
        variants = {
            "radar-best": {"modality": "radar", "encoder": "unet", "validation": {"macro_iou": 0.6}},
            "radar-other": {"modality": "radar", "encoder": "unet", "validation": {"macro_iou": 0.4}},
            "optical-best": {"modality": "optical", "encoder": "unet", "validation": {"macro_iou": 0.5}},
            "fused-best": {"modality": "fused", "encoder": "unet", "validation": {"macro_iou": 0.6}},
            "fused-resnet": {"modality": "fused", "encoder": "resnet-pretrained",
                             "validation": {"macro_iou": 0.7}},
        }
        self.assertEqual(select_variants(variants), ["radar-best", "optical-best", "fused-best"])
        with self.assertRaisesRegex(ValueError, "radar"):
            select_variants({name: variant for name, variant in variants.items() if "radar" not in name})
