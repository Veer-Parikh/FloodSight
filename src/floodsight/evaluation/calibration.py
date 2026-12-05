"""Validation-only decision rules and area sensitivity to abstention."""

import math

import numpy as np
import torch

from floodsight.data.labels import IGNORE
from floodsight.evaluation.segmentation import metrics


PERMANENT_OFFSETS = (0.0, 0.25, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 5.0, 6.0)
FLOOD_OFFSETS = (-1.0, -0.5, -0.25, 0.0, 0.25, 0.5, 1.0)
MAX_VALIDATION_FLOOD_DROP = 0.02


def counts(predicted, target):
    valid = target != IGNORE
    return np.bincount(3 * target[valid] + predicted[valid], minlength=9).reshape(3, 3)


def fit_rule(logits_by_model, target):
    """Select model and offsets on the inner validation fold."""
    valid = target != IGNORE
    labels = target[valid]
    if not labels.size:
        raise ValueError("validation has no evaluable pixels")
    arrays = {model: logits[valid] for model, logits in logits_by_model.items()}
    control = arrays["control"].argmax(axis=1)
    baseline = metrics(counts(control, labels))
    control_flood = baseline["classes"][2]["iou"]
    permanent = PERMANENT_OFFSETS if np.any(labels == 1) else (0.0,)
    flood = FLOOD_OFFSETS if np.any(labels == 2) else (0.0,)

    best = None
    for model, logits in arrays.items():
        for b1 in permanent:
            for b2 in flood:
                offsets = [0, b1, b2]
                predictions = (logits + offsets).argmax(axis=1)
                result = metrics(counts(predictions, labels))
                flood_iou = result["classes"][2]["iou"]
                if control_flood is not None and (
                    flood_iou is None or flood_iou < control_flood - MAX_VALIDATION_FLOOD_DROP
                ):
                    continue
                key = (result["macro_iou"], -abs(b1) - abs(b2), model == "control")
                if best is None or key > best[0]:
                    best = (key, {"model": model, "offsets": offsets, "validation": result,
                                  "control_validation": baseline})
    return best[1]


def predict(logits, rule):
    """Return adjusted argmax and the gap between its two best softmax scores."""
    shifted = logits + rule["offsets"]
    exponential = np.exp(shifted - shifted.max(axis=1, keepdims=True))
    normalized = exponential / exponential.sum(axis=1, keepdims=True)
    top_two = np.sort(normalized, axis=1)[:, -2:]
    return shifted.argmax(axis=1), top_two[:, 1] - top_two[:, 0]


def choose_margin(margins, coverage=0.8):
    if not len(margins) or not 0 < coverage <= 1:
        raise ValueError("margin fitting requires nonempty validation and coverage in (0, 1]")
    index = len(margins) - math.ceil(len(margins) * coverage)
    return float(np.partition(margins, index)[index])


def area_envelope(prediction, target, margin, threshold, pixel_km2):
    """Flood area if none or all of the abstained footprint is flooded."""
    valid = target != IGNORE
    retained = valid & (margin >= threshold)
    deferred = valid & ~retained
    lower = float(pixel_km2[retained & (prediction == 2)].sum())
    deferred_km2 = float(pixel_km2[deferred].sum())
    return {
        "classified_flood_km2": lower,
        "possible_flood_km2": lower + deferred_km2,
        "abstained_km2": deferred_km2,
        "labeled_flood_km2": float(pixel_km2[valid & (target == 2)].sum()),
        "evaluable_km2": float(pixel_km2[valid].sum()),
        "retained_pixel_fraction": float(retained.sum() / valid.sum()) if valid.any() else None,
        "retained_pixels": int(retained.sum()),
        "evaluable_pixels": int(valid.sum()),
    }
