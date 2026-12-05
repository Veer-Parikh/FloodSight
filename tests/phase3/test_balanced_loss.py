import unittest

import torch

from floodsight.models.balanced import balanced_loss, inverse_frequency_weights


class BalancedLossTest(unittest.TestCase):
    def test_rare_weight_is_capped_and_absent_class_is_finite(self):
        weights = inverse_frequency_weights(torch.tensor([400, 1, 0]))
        torch.testing.assert_close(weights, torch.tensor([1.0, 8.0, 1.0]))

    def test_balancing_changes_rare_gradient_and_preserves_ignore(self):
        logits = torch.zeros(1, 3, 1, 3, requires_grad=True)
        target = torch.tensor([[[0, 2, 255]]])
        weights = torch.tensor([1.0, 1.0, 4.0])
        loss = balanced_loss(logits, target, weights)
        loss.backward()
        self.assertGreater(abs(logits.grad[0, 2, 0, 1]), abs(logits.grad[0, 0, 0, 0]))
        torch.testing.assert_close(logits.grad[..., 2], torch.zeros(1, 3, 1))
        torch.testing.assert_close(
            balanced_loss(logits, torch.full_like(target, 255), weights),
            torch.tensor(0.0),
        )
