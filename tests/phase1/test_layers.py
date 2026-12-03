import unittest

import numpy as np
import torch
from torch.nn import functional as F

from floodsight.nn_scratch.layers import (
    batch_norm2d,
    batch_norm2d_backward,
    max_pool2d,
    max_pool2d_backward,
)


class LayerParityTest(unittest.TestCase):
    def test_overlapping_pool_routes_gradient_to_first_max(self):
        x = np.array([[[[0., 3., 0.], [3., 3., 3.], [0., 3., 0.]]]])
        tx = torch.tensor(x, requires_grad=True)
        expected = F.max_pool2d(tx, 2, stride=1)
        expected.sum().backward()
        actual = max_pool2d(x, 2, stride=1)
        np.testing.assert_array_equal(actual, expected.detach().numpy())
        np.testing.assert_array_equal(
            max_pool2d_backward(x, np.ones_like(actual), 2, stride=1), tx.grad.numpy()
        )

    def test_training_batch_norm_matches_torch(self):
        rng = np.random.default_rng(23)
        x = rng.normal(size=(2, 3, 4, 5))
        x[:, 0] = 1
        scale, shift = rng.normal(size=(2, 3))
        upstream = rng.normal(size=x.shape)
        tx, ts, tb = [torch.tensor(a, requires_grad=True) for a in (x, scale, shift)]
        expected = F.batch_norm(tx, None, None, ts, tb, training=True)
        expected.backward(torch.tensor(upstream))
        np.testing.assert_allclose(batch_norm2d(x, scale, shift), expected.detach().numpy(), atol=1e-12)
        for actual, tensor in zip(
            batch_norm2d_backward(x, scale, upstream), (tx, ts, tb), strict=True
        ):
            np.testing.assert_allclose(actual, tensor.grad.numpy(), atol=1e-12)
