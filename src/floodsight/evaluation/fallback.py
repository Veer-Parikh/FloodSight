"""Single-date classification using spectral contrast and a two-stage water decision."""

import numpy as np

from floodsight.evaluation.contextual import box_mean, contextual_features


def state_probabilities(water, permanent_given_water):
    return np.stack((1 - water, water * permanent_given_water, water * (1 - permanent_given_water)), axis=-1)


def relative_features(radar, optical):
    """Add scene-relative measurements without labels or cross-scene statistics."""
    base = contextual_features(radar, optical)
    valid = np.isfinite(base).all(axis=-1)
    extra = []
    # VV, VH, modified NDWI and NDWI help distinguish water from its surroundings.
    for index in (0, 1, 9, 10):
        plane = base[..., index]
        if valid.any():
            lower, center, upper = np.quantile(plane[valid], (.25, .5, .75))
            scale = upper - lower if upper > lower else 1.
        else:
            center, scale = 0., 1.
        extra.extend(((plane - center) / scale, plane - box_mean(plane, 15)))
    return np.concatenate((base, np.stack(extra, axis=-1).astype(np.float32)), axis=-1)
