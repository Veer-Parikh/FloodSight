import unittest

import numpy as np
import torch

from floodsight.models.resnet_unet import ResNetUNet
from floodsight.training.dataset import Patch, PatchDataset, fit_normalization


class DatasetTest(unittest.TestCase):
    def test_normalization_excludes_invalid_targets_and_shares_masks(self):
        patch = Patch("fixture", 0, 0, np.array([[[1, 3], [100, 200]],
                                                  [[2, 6], [30, np.nan]]], dtype=np.float32),
                      np.array([[0, 1], [255, 255]], dtype=np.uint8))
        normalization = fit_normalization([patch])
        np.testing.assert_allclose(normalization[0], [2, 4])
        np.testing.assert_allclose(normalization[1], [1, 2])
        radar, radar_labels = PatchDataset([patch], [0], normalization)[0]
        optical, optical_labels = PatchDataset([patch], [1], normalization)[0]
        torch.testing.assert_close(radar_labels, optical_labels)
        self.assertEqual(radar[0, 1, 1].item(), 0)
        self.assertEqual(optical[0, 1, 1].item(), 0)
        self.assertNotEqual(radar[0, 1, 0].item(), 0)

    def test_resnet_decoder_aligns_with_odd_input(self):
        torch.set_num_threads(1)
        model = ResNetUNet(8, [2, 3, 4]).eval()
        with torch.inference_mode():
            output = model(torch.randn(1, 8, 33, 49))
        self.assertEqual(output.shape, (1, 3, 33, 49))
