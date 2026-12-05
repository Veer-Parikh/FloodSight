"""Area and overlap handling for the Phase 1 EPSG:4326 chip grids."""

from dataclasses import dataclass

import numpy as np

from floodsight.data.labels import IGNORE


@dataclass(frozen=True)
class Grid:
    crs: str
    transform: tuple[float, ...]
    width: int
    height: int

    def __post_init__(self):
        if self.crs != "EPSG:4326":
            raise ValueError("area calculation requires EPSG:4326")
        dx, x_shear, west, y_shear, dy, north = self.transform
        if not np.isfinite(self.transform).all() or x_shear or y_shear or dx <= 0 or dy >= 0:
            raise ValueError("area calculation requires a finite north-up grid")
        if self.width <= 0 or self.height <= 0:
            raise ValueError("grid dimensions must be positive")
        east, south = west + self.width * dx, north + self.height * dy
        if not (-180 <= west < east <= 180 and -90 <= south < north <= 90):
            raise ValueError("grid must stay within WGS84 bounds without crossing the antimeridian")

    @property
    def shape(self):
        return self.height, self.width

    @property
    def bounds(self):
        dx, _, west, _, dy, north = self.transform
        return west, north + self.height * dy, west + self.width * dx, north


def _row_area_km2(grid):
    dx, _, _, _, dy, north = grid.transform
    latitudes = np.deg2rad(north + dy * np.arange(grid.height + 1))
    t = np.sin(latitudes)
    # Integrate the WGS84 ellipsoid surface element between row edges.
    a = 6378137.0
    flattening = 1 / 298.257223563
    e2 = flattening * (2 - flattening)
    e = np.sqrt(e2)
    primitive = (t / (1 - e2 * t**2) + np.arctanh(e * t) / e) / 2
    return -np.diff(primitive) * (a**2 * (1 - e2) * np.deg2rad(dx) / 1e6)


def flood_area(grid, target, prediction):
    """Measure class 2 in km² on the same valid target footprint."""
    if target.shape != grid.shape or prediction.shape != grid.shape:
        raise ValueError("area masks must match the grid dimensions")
    valid = target != IGNORE
    if (valid & (prediction == IGNORE)).any():
        raise ValueError("prediction is missing inside the valid footprint")
    square_km = _row_area_km2(grid)
    return {
        "valid_km2": float(valid.sum(axis=1) @ square_km),
        "labeled_flood_km2": float((target == 2).sum(axis=1) @ square_km),
        "predicted_flood_km2": float((valid & (prediction == 2)).sum(axis=1) @ square_km),
    }


def _overlap(current, previous):
    west, south, east, north = current.bounds
    old_west, old_south, old_east, old_north = previous.bounds
    dx, _, _, _, dy, _ = current.transform
    tolerance = 1e-6
    if (min(east, old_east) - max(west, old_west) <= dx * tolerance
            or min(north, old_north) - max(south, old_south) <= -dy * tolerance):
        return None
    old_dx, _, _, _, old_dy, _ = previous.transform
    row, col = (old_north - north) / dy, (old_west - west) / dx
    # Compare both origins and far edges in current pixel units.
    errors = (abs(row - round(row)), abs(col - round(col)),
              abs(old_dx / dx - 1) * previous.width,
              abs(old_dy / dy - 1) * previous.height)
    if max(errors) > tolerance:
        raise ValueError("overlapping chips must share a shared pixel grid")
    row, col = round(row), round(col)
    top, left = max(0, row), max(0, col)
    bottom, right = min(current.height, row + previous.height), min(current.width, col + previous.width)
    return (np.s_[top:bottom, left:right],
            np.s_[top - row:bottom - row, left - col:right - col])


class Coverage:
    """Keep the first valid observation at each overlapping aligned pixel."""

    def __init__(self):
        self._claimed = []

    def claim(self, grid, valid):
        if valid.shape != grid.shape or valid.dtype != np.bool_:
            raise ValueError("valid coverage must be a boolean mask matching the grid")
        unique = valid.copy()
        for previous, footprint in self._claimed:
            slices = _overlap(grid, previous)
            if slices is not None:
                current_slice, previous_slice = slices
                unique[current_slice] &= ~footprint[previous_slice]
        self._claimed.append((grid, unique.copy()))
        return unique
