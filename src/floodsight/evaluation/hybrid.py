"""Use a permanent-water specialist without changing the base flood mask."""

import numpy as np

from floodsight.evaluation.calibration import counts
from floodsight.evaluation.segmentation import metrics


_CUTOFFS = (0.20, 0.25, 0.30, 0.35, 0.40, 0.50, 0.60, 0.70, 0.80, 0.90, 0.95)


def keep_flood(control, permanent_probability, threshold):
    if threshold is None:
        return control.copy()
    return np.where((control == 0) & (permanent_probability >= threshold), 1, control)


def fit_threshold(control, permanent_probability, target):
    baseline = metrics(counts(control, target))
    if not baseline["classes"][1]["support"]:
        return None
    best = (baseline["macro_iou"], 1.0)
    cutoff = None
    for threshold in _CUTOFFS:
        scores = metrics(counts(keep_flood(control, permanent_probability, threshold), target))
        land, permanent, _ = scores["classes"]
        original_land = baseline["classes"][0]["iou"]
        if (permanent["precision"] is None or permanent["precision"] < 0.25
                or (original_land is not None and land["iou"] < original_land - 0.01)):
            continue
        key = (scores["macro_iou"], threshold)
        if key > best:
            best, cutoff = key, threshold
    return cutoff


def permanent_score(logits):
    shifted = logits - logits.max(axis=1, keepdims=True)
    exponentials = np.exp(shifted)
    return exponentials[:, 1] / exponentials.sum(axis=1)
