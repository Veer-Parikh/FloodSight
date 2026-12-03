"""NCHW max pooling and stateless training-mode batch normalization."""

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view


_SPATIAL_BATCH_AXES = (0, 2, 3)


def _pool_windows(x, size, stride):
    if type(size) is not int or size < 1 or type(stride) is not int or stride < 1:
        raise ValueError("pool window and stride must be positive integers")
    if x.ndim != 4 or min(x.shape[-2:]) < size:
        raise ValueError("pool window must fit the NCHW input")
    windows = sliding_window_view(x, (size, size), axis=(-2, -1))
    windows = windows[:, :, ::stride, ::stride]
    return windows.reshape(*windows.shape[:-2], size * size)


def max_pool2d(x, size, *, stride):
    """Take the maximum within each square window, without padding."""
    return _pool_windows(x, size, stride).max(axis=-1)


def max_pool2d_backward(x, upstream, size, *, stride):
    """Send gradients to the first maximum and sum overlapping contributions."""
    windows = _pool_windows(x, size, stride)
    if upstream.shape != windows.shape[:-1]:
        raise ValueError("upstream gradient must match the pooled output shape")
    winners = windows.argmax(axis=-1)
    oh, ow = upstream.shape[-2:]
    dx = np.zeros(x.shape, dtype=upstream.dtype)
    for row in range(size):
        for col in range(size):
            dx[:, :, row:row + oh * stride:stride, col:col + ow * stride:stride] += np.where(
                winners == row * size + col, upstream, 0
            )
    return dx


def _normalize(x, scale, epsilon):
    if x.ndim != 4 or scale.shape != (x.shape[1],):
        raise ValueError("expected NCHW input and one scale per channel")
    if x.shape[0] * x.shape[2] * x.shape[3] < 2:
        raise ValueError("batch normalization requires at least two values per channel")
    if not np.isfinite(epsilon) or epsilon <= 0:
        raise ValueError("epsilon must be finite and positive")
    centered = x - x.mean(axis=_SPATIAL_BATCH_AXES, keepdims=True)
    inv_std = (np.square(centered).mean(axis=_SPATIAL_BATCH_AXES, keepdims=True) + epsilon) ** -0.5
    return centered * inv_std, inv_std


def batch_norm2d(x, scale, shift, *, epsilon=1e-5):
    """Normalize each channel over the batch and spatial dimensions."""
    normalized, _ = _normalize(x, scale, epsilon)
    if shift.shape != scale.shape:
        raise ValueError("expected one shift per channel")
    return normalized * scale[None, :, None, None] + shift[None, :, None, None]


def batch_norm2d_backward(x, scale, upstream, *, epsilon=1e-5):
    """Return gradients with respect to input, scale and shift."""
    normalized, inv_std = _normalize(x, scale, epsilon)
    if upstream.shape != x.shape:
        raise ValueError("upstream gradient must match the input shape")
    product = upstream * normalized
    dx = scale[None, :, None, None] * inv_std * (
        upstream
        - upstream.mean(axis=_SPATIAL_BATCH_AXES, keepdims=True)
        - normalized * product.mean(axis=_SPATIAL_BATCH_AXES, keepdims=True)
    )
    return dx, product.sum(axis=_SPATIAL_BATCH_AXES), upstream.sum(axis=_SPATIAL_BATCH_AXES)
