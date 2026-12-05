import unittest

import torch

from floodsight.evaluation.retrain import focal_loss


class RetrainingTest(unittest.TestCase):
    def test_hard_negative_cost_and_ignored_gradients(self):
        predictions = torch.tensor([[[[3., -3., 0.]], [[0., 0., 0.]], [[-3., 3., 0.]]]],
                                   requires_grad=True)
        target = torch.tensor([[[0, 0, 255]]])
        loss = focal_loss(predictions, target)
        loss.backward()
        grad = predictions.grad[0, :, 0]
        self.assertGreater(grad[:, 1].abs().sum(), grad[:, 0].abs().sum())
        self.assertEqual(grad[:, 2].abs().sum().item(), 0.)
