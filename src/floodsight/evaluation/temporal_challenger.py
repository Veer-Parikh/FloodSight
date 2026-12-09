"""Relative radar-history features and an event-balanced validation rule."""

import numpy as np

from floodsight.evaluation.calibration import counts
from floodsight.evaluation.contextual import box_mean, contextual_features
from floodsight.evaluation.fallback import relative_features
from floodsight.evaluation.precision import predict
from floodsight.evaluation.segmentation import metrics


THRESHOLDS = (None, .25, .35, .45, .55, .65)


def history_features(radar, optical, history):
    base = contextual_features(radar, optical, history)
    local = relative_features(radar, optical)[..., -8:]
    valid = np.isfinite(base).all(axis=-1)
    extra = []
    for change in history[2:4]:
        change = np.where(valid, change, np.nan)
        center = np.median(change[valid]) if valid.any() else 0.
        smooth = box_mean(change, 15)
        extra.extend((change - center, change - smooth, smooth - center))
    result = np.concatenate((base, local, np.stack(extra, axis=-1)), axis=-1)
    result[~valid] = np.nan
    return result.astype(np.float32, copy=False)


def fold_events(events, held_out):
    order = sorted(events)
    if held_out not in order or len(order) < 4:
        raise ValueError("need an outer event and at least three different development events")
    index = order.index(held_out)
    remaining = order[index + 1:] + order[:index]
    return remaining[2:], remaining[:2]


def mean_event_iou(matrices):
    rows = [metrics(matrix)["classes"][2] for matrix in matrices]
    supported = [row["iou"] for row in rows if row["support"] > 0]
    return float(np.mean(supported)) if supported else None


def choose_policy(scores, targets):
    """Choose model and operating point using only the supplied validation events."""
    rules = []
    for model, by_event in scores.items():
        for threshold in THRESHOLDS:
            matrices = [counts(predict(values, values[:, 2], threshold), target)
                        for values, target in zip(by_event, targets, strict=True)]
            pooled = metrics(np.sum(matrices, axis=0))["classes"][2]
            mean = mean_event_iou(matrices)
            passes = ((pooled["precision"] or 0) >= .75 and (pooled["recall"] or 0) >= .65)
            rules.append({"model": model, "threshold": threshold, "passes_validation_gate": passes,
                          "mean_event_iou": mean, "flood": pooled})
    eligible = [rule for rule in rules if rule["passes_validation_gate"]] or [
        rule for rule in rules if rule["threshold"] is None]
    return max(eligible, key=lambda rule: (rule["mean_event_iou"] or 0, rule["flood"]["iou"] or 0,
                                           rule["threshold"] is None))
