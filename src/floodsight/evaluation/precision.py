"""Validation-only optimization of the floodwater operating point."""

import numpy as np

from floodsight.data.labels import IGNORE


def fit_operating_point(scores, target, minimum_precision, minimum_recall):
    """Select among predeclared scores while prioritizing the validation recall floor."""
    valid = target != IGNORE
    flood = target[valid] == 2
    support = int(flood.sum())
    if not support:
        return {"model": "reference", "threshold": None, "validation": None,
                "validation_precision_gate": False, "validation_recall_gate": False}
    best = None
    for model, probabilities in scores.items():
        values = probabilities[valid]
        order = np.argsort(-values, kind="stable")
        ordered = values[order]
        # Threshold equality includes every observation at the same score.
        ends = np.flatnonzero(np.r_[ordered[1:] != ordered[:-1], True])
        true_positive = np.cumsum(flood[order])[ends]
        precision = true_positive / (ends + 1)
        recall = true_positive / support
        iou = true_positive / (support + ends + 1 - true_positive)
        precision_gate = precision >= minimum_precision
        recall_gate = recall >= minimum_recall
        # Among feasible rules maximize IoU, otherwise protect recall before seeking IoU.
        index = int(np.lexsort((ordered[ends], recall, iou, precision_gate, recall_gate))[-1])
        key = (bool(recall_gate[index]), bool(precision_gate[index]), iou[index], recall[index],
               model == "reference")
        if best is None or key > best[0]:
            best = (key, {"model": model, "threshold": float(ordered[ends[index]]),
                          "validation": {"precision": float(precision[index]), "recall": float(recall[index]),
                                         "iou": float(iou[index]), "support": support},
                          "validation_precision_gate": key[1], "validation_recall_gate": key[0]})
    return best[1]


def predict(reference, scores, threshold):
    """Retain the reference non-flood decision when flood evidence is insufficient."""
    if threshold is None:
        return reference.argmax(axis=1)
    return np.where(scores >= threshold, 2, reference[:, :2].argmax(axis=1))
