"""Valid-pixel cross-entropy and class-balanced soft Dice."""

import torch
from torch.nn import functional as F

from floodsight.data.labels import IGNORE


def segmentation_loss(logits, target, name):
    if name not in ("ce", "dice", "combined"):
        raise ValueError(f"unknown loss: {name}")
    valid = target != IGNORE
    scores = logits.movedim(1, -1)[valid]
    labels = target[valid]
    if labels.numel() == 0:
        return scores.sum()
    if name == "ce":
        return F.cross_entropy(scores, labels)

    one_hot = F.one_hot(labels, scores.shape[1]).to(scores.dtype)
    probabilities = scores.softmax(dim=1)
    present = one_hot.sum(dim=0) > 0
    overlap = (probabilities * one_hot).sum(dim=0)
    denominator = probabilities.sum(dim=0) + one_hot.sum(dim=0)
    dice = 1 - (2 * overlap[present] / denominator[present]).mean()
    if name == "dice":
        return dice
    return (F.cross_entropy(scores, labels) + dice) / 2
