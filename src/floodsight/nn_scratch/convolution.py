"""NCHW cross-correlation with scalar stride and symmetric zero padding."""

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view


def _prepare(x, weights, stride, padding):
    if type(stride) is not int or stride < 1:
        raise ValueError("stride must be a positive integer")
    if type(padding) is not int or padding < 0:
        raise ValueError("padding must be a nonnegative integer")
    if x.ndim != 4 or weights.ndim != 4 or x.shape[1] != weights.shape[1]:
        raise ValueError("expected NCHW inputs and OIHW weights with matching channels")
    kh, kw = weights.shape[-2:]
    h, w = x.shape[-2:]
    if not kh or not kw or kh > h + 2 * padding or kw > w + 2 * padding:
        raise ValueError("kernel must fit the padded input")

    padded = np.pad(x, ((0, 0), (0, 0), (padding, padding), (padding, padding)))
    oh = (padded.shape[-2] - kh) // stride + 1
    ow = (padded.shape[-1] - kw) // stride + 1
    return padded, (oh, ow)


def _check_bias(bias, weights):
    if bias.shape != (weights.shape[0],):
        raise ValueError("expected one bias per output channel")


def _check_gradient(upstream, x, weights, output_size):
    if upstream.shape != (x.shape[0], weights.shape[0], *output_size):
        raise ValueError("upstream gradient must match the output shape")


def conv2d_naive(x, weights, bias, *, stride=1, padding=0):
    """Compute cross-correlation with explicit spatial loops."""
    padded, (oh, ow) = _prepare(x, weights, stride, padding)
    _check_bias(bias, weights)
    kh, kw = weights.shape[-2:]
    output = np.empty((x.shape[0], weights.shape[0], oh, ow),
                      dtype=np.result_type(x, weights, bias))
    for row in range(oh):
        for col in range(ow):
            top, left = row * stride, col * stride
            patch = padded[:, :, top:top + kh, left:left + kw]
            for channel, kernel in enumerate(weights):
                output[:, channel, row, col] = (patch * kernel).sum(axis=(1, 2, 3)) + bias[channel]
    return output


def conv2d_naive_backward(x, weights, upstream, *, stride=1, padding=0):
    """Return gradients with respect to input, weights and bias."""
    padded, (oh, ow) = _prepare(x, weights, stride, padding)
    _check_gradient(upstream, x, weights, (oh, ow))
    kh, kw = weights.shape[-2:]
    dx = np.zeros_like(padded, dtype=np.result_type(weights, upstream))
    dw = np.zeros_like(weights, dtype=np.result_type(x, upstream))
    for row in range(oh):
        for col in range(ow):
            top, left = row * stride, col * stride
            region = np.s_[:, :, top:top + kh, left:left + kw]
            patch = padded[region]
            for channel, kernel in enumerate(weights):
                gradient = upstream[:, channel, row, col, None, None, None]
                dx[region] += gradient * kernel
                dw[channel] += (gradient * patch).sum(axis=0)
    h, w = x.shape[-2:]
    return dx[:, :, padding:padding + h, padding:padding + w], dw, upstream.sum(axis=(0, 2, 3))


def _columns(padded, weights, stride, oh, ow):
    windows = sliding_window_view(padded, weights.shape[-2:], axis=(-2, -1))
    return windows[:, :, ::stride, ::stride].transpose(0, 2, 3, 1, 4, 5).reshape(
        padded.shape[0] * oh * ow, np.prod(weights.shape[1:])
    )


def conv2d_im2col(x, weights, bias, *, stride=1, padding=0):
    """Compute cross-correlation by multiplying flattened patches and kernels."""
    padded, (oh, ow) = _prepare(x, weights, stride, padding)
    _check_bias(bias, weights)
    columns = _columns(padded, weights, stride, oh, ow)
    kernels = weights.reshape(weights.shape[0], -1)
    output = columns @ kernels.T + bias
    return output.reshape(x.shape[0], oh, ow, weights.shape[0]).transpose(0, 3, 1, 2)


def conv2d_im2col_backward(x, weights, upstream, *, stride=1, padding=0):
    """Multiply flattened gradients, then scatter overlapping input patches."""
    padded, (oh, ow) = _prepare(x, weights, stride, padding)
    _check_gradient(upstream, x, weights, (oh, ow))
    channels, kh, kw = weights.shape[1:]
    columns = _columns(padded, weights, stride, oh, ow)
    gradients = upstream.transpose(0, 2, 3, 1).reshape(-1, weights.shape[0])
    dw = (gradients.T @ columns).reshape(weights.shape)
    patches = (gradients @ weights.reshape(weights.shape[0], -1)).reshape(
        x.shape[0], oh, ow, channels, kh, kw
    )
    dx = np.zeros_like(padded, dtype=patches.dtype)
    for row in range(kh):
        for col in range(kw):
            dx[:, :, row:row + oh * stride:stride, col:col + ow * stride:stride] += (
                patches[:, :, :, :, row, col].transpose(0, 3, 1, 2)
            )
    h, w = x.shape[-2:]
    return dx[:, :, padding:padding + h, padding:padding + w], dw, gradients.sum(axis=0)
