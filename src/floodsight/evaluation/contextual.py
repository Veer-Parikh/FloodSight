"""Radar and optical pixel features with masked spatial context."""

import numpy as np

from floodsight.data.labels import IGNORE


def _box_sum(values, radius):
    padded = np.pad(values, radius, constant_values=0)
    totals = np.pad(padded, ((1, 0), (1, 0))).cumsum(axis=0, dtype=np.float64).cumsum(axis=1)
    width = 2 * radius + 1
    return totals[width:, width:] - totals[width:, :-width] - totals[:-width, width:] + totals[:-width, :-width]


def box_mean(values, radius):
    valid = np.isfinite(values)
    counts = _box_sum(valid, radius)
    total = _box_sum(np.where(valid, values, 0), radius)
    return np.divide(total, counts, out=np.full_like(total, np.nan), where=counts > 0).astype(np.float32)


def _difference(a, b):
    denominator = np.abs(a) + np.abs(b)
    return np.divide(a - b, denominator, out=np.zeros_like(a), where=denominator > 0)


def contextual_features(radar, optical, history=None):
    """Use whole-chip neighborhoods without using any label in feature extraction."""
    red, green, _, nir, swir, _ = optical
    vv, vh = radar
    valid = np.isfinite(radar).all(axis=0) & np.isfinite(optical).all(axis=0)
    water = _difference(green, swir)
    ndwi = _difference(green, nir)
    vegetation = _difference(nir, red)
    planes = [*radar, *optical, vv - vh, water, ndwi, vegetation]
    smooth = [vv, vh, water, ndwi, vegetation]
    if history is not None:
        valid &= np.isfinite(history).all(axis=0)
        planes.extend(history)
        smooth.extend(history[:4])
    for radius in (1, 5):
        means = [box_mean(np.where(valid, plane, np.nan), radius) for plane in smooth]
        planes.extend(means)
        if radius == 5:
            for plane, mean in zip(smooth[:2], means):
                moment = box_mean(np.where(valid, plane**2, np.nan), radius)
                planes.append(np.sqrt(np.maximum(moment - mean**2, 0)))
    result = np.stack(planes, axis=-1)
    result[~valid] = np.nan
    return result


def sample_indices(target, rng, limit):
    valid = np.flatnonzero(target != IGNORE)
    if len(valid) <= limit:
        return valid
    sample = rng.choice(valid, limit, replace=False)
    rare = np.setdiff1d(np.flatnonzero(target == 1), sample, assume_unique=True)
    return np.concatenate((sample, rng.choice(rare, min(len(rare), limit // 6), replace=False)))
