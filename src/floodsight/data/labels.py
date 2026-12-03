"""Derive three-class proxy labels from aligned hand and permanent-water rasters."""

import numpy as np


IGNORE = 255


def derive(hand, permanent):
    """Return land (0), permanent water (1), floodwater proxy (2), or ignore (255)."""
    hand, permanent = np.ma.asarray(hand), np.ma.asarray(permanent)
    if hand.shape != permanent.shape:
        raise ValueError("hand and permanent-water masks must have the same shape")
    available = ~(np.ma.getmaskarray(hand) | np.ma.getmaskarray(permanent))
    target = np.full(hand.shape, IGNORE, dtype=np.uint8)
    target[available & (hand.data == 0) & (permanent.data == 0)] = 0
    target[available & (hand.data == 1) & (permanent.data == 1)] = 1
    target[available & (hand.data == 1) & (permanent.data == 0)] = 2
    return target
