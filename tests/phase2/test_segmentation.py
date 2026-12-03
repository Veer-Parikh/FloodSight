import unittest

import torch

from floodsight.evaluation.segmentation import confusion, metrics
from floodsight.models.losses import segmentation_loss
from floodsight.models.unet import UNet
from floodsight.training.patches import augment


class SegmentationTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_unet_preserves_odd_spatial_dimensions(self):
        model = UNet(2, width=4)
        self.assertEqual(model(torch.zeros(1, 2, 15, 19)).shape, (1, 3, 15, 19))

    def test_tiny_overfit(self):
        torch.manual_seed(7)
        model = UNet(1, width=4)
        inputs = torch.rand((1, 1, 16, 16))
        labels = (inputs[:, 0] * 3).long()
        optimizer = torch.optim.Adam(model.parameters(), lr=0.02)
        initial = segmentation_loss(model(inputs), labels, "combined").item()
        for _ in range(60):
            optimizer.zero_grad()
            final = segmentation_loss(model(inputs), labels, "combined")
            final.backward()
            optimizer.step()
        self.assertLess(final.item(), initial * 0.2)

    def test_losses_mask_pixels_and_support_empty_batches(self):
        target = torch.tensor([[[0, 255]]])
        for name in ("ce", "dice", "combined"):
            logits = torch.randn(1, 3, 1, 2, requires_grad=True)
            loss = segmentation_loss(logits, target, name)
            self.assertTrue(torch.isfinite(loss))
            loss.backward()
            torch.testing.assert_close(logits.grad[..., 1], torch.zeros(1, 3, 1))
            logits.grad = None
            empty = segmentation_loss(logits, torch.full_like(target, 255), name)
            self.assertEqual(empty.item(), 0)
            empty.backward()
            self.assertEqual(logits.grad.abs().sum().item(), 0)

    def test_metrics_ignore_nodata_and_report_undefined(self):
        counts = confusion(torch.tensor([[0, 2, 1, 1]]), torch.tensor([[0, 0, 1, 255]]))
        result = metrics(counts)
        self.assertEqual(result["classes"][0]["recall"], 0.5)
        self.assertEqual(result["classes"][1]["iou"], 1.0)
        self.assertIsNone(result["classes"][2]["recall"])
        self.assertEqual(result["classes"][2]["iou"], 0.0)

    def test_geometric_augmentation_preserves_alignment(self):
        image = torch.arange(16).reshape(1, 4, 4)
        label = image[0].clone()
        for code in range(8):
            transformed, target = augment(image, label, code)
            torch.testing.assert_close(transformed[0], target)
