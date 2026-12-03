"""Threshold baselines for binary surface-water labels (0 dry, 1 water)."""

import numpy as np


def _scores(values):
    return np.ma.asarray(values, dtype=np.float64).filled(np.nan)


def ndwi(green, nir):
    """Calculate (green - NIR) / (green + NIR) on like-scaled bands."""
    green, nir = _scores(green), _scores(nir)
    if green.shape != nir.shape:
        raise ValueError("optical bands must have the same shape")
    valid = np.isfinite(green) & np.isfinite(nir)
    with np.errstate(invalid="ignore"):
        denominator = green + nir
        return np.divide(
            green - nir, denominator, out=np.full(green.shape, np.nan),
            where=valid & (denominator != 0),
        )


def _paired_pixels(vh_db, optical_ndwi, labels):
    vh_db, optical_ndwi = _scores(vh_db), _scores(optical_ndwi)
    labels = _scores(labels)
    if vh_db.shape != optical_ndwi.shape or vh_db.shape != labels.shape:
        raise ValueError("radar, optical and labels must have the same shape")
    labeled = np.isin(labels, (0, 1))
    valid = labeled & np.isfinite(vh_db) & np.isfinite(optical_ndwi)
    return vh_db[valid], optical_ndwi[valid], labels[valid] == 1, int(labeled.sum())


def _fit_cutoff(scores, water):
    order = np.argsort(-scores)
    sorted_scores = scores[order]
    # Compare only cutoffs that include every pixel tied at the boundary.
    ends = np.flatnonzero(np.r_[sorted_scores[1:] != sorted_scores[:-1], True])
    intersection = np.cumsum(water[order])[ends]
    union = ends + 1 + water.sum() - intersection
    return float(sorted_scores[ends[np.argmax(intersection / union)]])


def fit(train_vh_db, train_ndwi, train_labels):
    """Fit both thresholds by water IoU on shared training pixels only."""
    vh, optical, water, _ = _paired_pixels(train_vh_db, train_ndwi, train_labels)
    if not water.any() or water.all():
        raise ValueError("training coverage must include water and non-water")
    return {"vh_db": -_fit_cutoff(-vh, water), "ndwi": _fit_cutoff(optical, water)}


def _iou(prediction, water):
    union = int(np.count_nonzero(prediction | water))
    return int(np.count_nonzero(prediction & water)) / union if union else None


def evaluate(thresholds, vh_db, optical_ndwi, labels):
    """Measure fixed thresholds on the same labeled, finite pixel coverage."""
    vh, optical, water, labeled_count = _paired_pixels(vh_db, optical_ndwi, labels)
    return {
        "task": "binary_surface_water",
        "labeled_pixels": labeled_count,
        "evaluated_pixels": water.size,
        "water_pixels": int(water.sum()),
        "coverage": water.size / labeled_count if labeled_count else None,
        "iou": {
            "vh": _iou(vh <= thresholds["vh_db"], water),
            "ndwi": _iou(optical >= thresholds["ndwi"], water),
        },
    }
