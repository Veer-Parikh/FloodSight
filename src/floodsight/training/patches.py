"""Matched rotations and flips for image/target pairs."""

import torch


def augment(image, target, code):
    turns = code % 4
    image, target = torch.rot90(image, turns, (-2, -1)), torch.rot90(target, turns, (-2, -1))
    if code >= 4:
        image, target = image.flip(-1), target.flip(-1)
    return image, target
