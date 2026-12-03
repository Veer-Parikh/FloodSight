"""Per-class scores aggregated from valid pixel confusion counts."""

import torch

from floodsight.data.labels import IGNORE


def confusion(predictions, labels, classes=3):
    if predictions.shape != labels.shape:
        raise ValueError("predictions and labels must have the same shape")
    valid = labels != IGNORE
    actual, predicted = labels[valid], predictions[valid]
    if ((actual < 0) | (actual >= classes) | (predicted < 0) | (predicted >= classes)).any():
        raise ValueError("valid pixels must have class IDs within the confusion matrix")
    return torch.bincount(actual * classes + predicted, minlength=classes**2).reshape(classes, classes)


def _ratio(numerator, denominator):
    return numerator / denominator if denominator else None


def metrics(counts):
    classes = []
    for index in range(len(counts)):
        correct = int(counts[index, index])
        actual = int(counts[index].sum())
        predicted = int(counts[:, index].sum())
        classes.append({
            "class_id": index,
            "support": actual,
            "iou": _ratio(correct, actual + predicted - correct),
            "dice": _ratio(2 * correct, actual + predicted),
            "precision": _ratio(correct, predicted),
            "recall": _ratio(correct, actual),
        })
    supported = [row["iou"] for row in classes if row["support"]]
    return {"classes": classes, "macro_iou": _ratio(sum(supported), len(supported)),
            "evaluated_pixels": int(counts.sum())}
