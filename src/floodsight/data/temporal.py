"""Assemble an aligned dual-polarization history before verified flood onset."""

from dataclasses import dataclass
from datetime import datetime, timezone

import numpy as np


@dataclass(frozen=True)
class Observation:
    item_id: str
    acquired: datetime
    vv_vh: np.ndarray


def summarize_history(observations, verified_onset, minimum_observations=2):
    """Return a robust median and joint valid support for earlier observations."""
    if verified_onset.utcoffset() is None:
        raise ValueError("verified flood onset must include a timezone")
    if minimum_observations < 2:
        raise ValueError("temporal history requires repeated observations")
    observations = tuple(observations)
    if not observations:
        raise ValueError("no temporal observations supplied")
    items = set()
    days = set()
    images = []
    shape = observations[0].vv_vh.shape
    if len(shape) != 3 or shape[0] != 2:
        raise ValueError("expected paired VV and VH on a shared grid")
    for item in observations:
        if not item.item_id or item.item_id in items:
            raise ValueError("observations must have distinct item IDs")
        if item.acquired.utcoffset() is None or item.acquired >= verified_onset:
            raise ValueError("observations must precede verified onset")
        day = item.acquired.astimezone(timezone.utc).date()
        if day in days:
            raise ValueError("multiple slices on the same UTC day are not independent observations")
        days.add(day)
        if item.vv_vh.shape != shape:
            raise ValueError("all observation grids must have matching dimensions")
        images.append(item.vv_vh)
        items.add(item.item_id)
    stack = np.stack(images)
    valid = np.isfinite(stack).all(axis=1)
    support = valid.sum(axis=0)
    masks = np.broadcast_to(~valid[:, None, :, :], stack.shape)
    median = np.ma.median(np.ma.array(stack, mask=masks), axis=0).filled(np.nan)
    median[:, support < minimum_observations] = np.nan
    return median, support
