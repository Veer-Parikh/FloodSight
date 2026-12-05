"""Train-only class weighting for the follow-up segmentation experiment."""

import torch
from torch.nn import functional as F

from floodsight.data.labels import IGNORE
from floodsight.models.losses import segmentation_loss


def inverse_frequency_weights(support):
    """Upweight rare observed classes by at most eight times."""
    support = support.to(torch.float32)
    weights = (support.max() / support.clamp_min(1)).sqrt().clamp(max=8)
    return torch.where(support > 0, weights, torch.ones_like(weights))


def balanced_loss(logits, target, class_weights):
    valid = target != IGNORE
    scores = logits.movedim(1, -1)[valid]
    if scores.shape[0] == 0:
        return scores.sum()
    weighted_ce = F.cross_entropy(scores, target[valid], weight=class_weights)
    return (weighted_ce + segmentation_loss(logits, target, "dice")) / 2
