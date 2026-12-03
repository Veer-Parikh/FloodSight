import unittest

import numpy as np
import torch
from torch.nn.functional import conv2d as torch_conv2d

from floodsight.nn_scratch.convolution import (
    conv2d_im2col,
    conv2d_im2col_backward,
    conv2d_naive,
    conv2d_naive_backward,
)


class ConvolutionParityTest(unittest.TestCase):
    def test_forward_and_gradients_match_torch(self):
        rng = np.random.default_rng(19)
        x = rng.normal(size=(2, 2, 5, 6))
        weights = rng.normal(size=(3, 2, 2, 3))
        bias = rng.normal(size=3)
        for stride, padding in [(1, 0), (1, 1), (2, 1), (2, 0)]:
            tx, tw, tb = [torch.tensor(a, requires_grad=True) for a in (x, weights, bias)]
            expected = torch_conv2d(tx, tw, tb, stride=stride, padding=padding)
            upstream = rng.normal(size=tuple(expected.shape))
            expected.backward(torch.tensor(upstream))
            for forward, backward in [
                (conv2d_naive, conv2d_naive_backward),
                (conv2d_im2col, conv2d_im2col_backward),
            ]:
                with self.subTest(stride=stride, padding=padding, method=forward.__name__):
                    settings = dict(stride=stride, padding=padding)
                    actual = forward(x, weights, bias, **settings)
                    gradients = backward(x, weights, upstream, **settings)
                    np.testing.assert_allclose(actual, expected.detach().numpy(), atol=1e-12)
                    for actual_grad, tensor in zip(gradients, (tx, tw, tb), strict=True):
                        np.testing.assert_allclose(actual_grad, tensor.grad.numpy(), atol=1e-12)
