"""Build a deterministic manifest from an explicit list of local GeoTIFFs."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import rasterio
from rasterio.transform import Affine
from rasterio.errors import RasterioError


def _inspect(root, relative_path, bands):
    relative = Path(relative_path)
    path = (root / relative).resolve()
    if relative.is_absolute() or not path.is_relative_to(root):
        raise ValueError(f"product path must be relative to the raw root: {relative_path}")

    try:
        with rasterio.Env(GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR"), rasterio.open(
            path, GEOREF_SOURCES="INTERNAL"
        ) as raster:
            if raster.driver != "GTiff" or raster.crs is None:
                raise ValueError(f"{relative_path}: expected a georeferenced GeoTIFF")
            if raster.count != len(bands):
                raise ValueError(f"{relative_path}: band count does not match {bands}")
            grid = {
                "crs": raster.crs.to_string(),
                "transform": list(raster.transform)[:6],
                "width": raster.width,
                "height": raster.height,
            }
            valid_pixels = 0
            for _, window in raster.block_windows(1):
                values = raster.read(window=window, masked=True)
                valid = ~np.ma.getmaskarray(values) & np.isfinite(values.data)
                valid_pixels += int(np.count_nonzero(valid.all(axis=0)))
        with path.open("rb") as handle:
            digest = hashlib.file_digest(handle, "sha256").hexdigest()
    except (OSError, RasterioError) as exc:
        raise ValueError(f"cannot read raster {relative_path}: {exc}") from exc
    return grid, {
        "path": relative.as_posix(),
        "sha256": digest,
        "bands": bands,
        "valid_pixels": valid_pixels,
    }


def _same_grid(reference, grid):
    fields = ("crs", "width", "height")
    if any(reference[key] != grid[key] for key in fields):
        return False
    reference_transform = Affine(*reference["transform"])
    transform = Affine(*grid["transform"])
    relative = ~reference_transform @ transform
    for col in (0, grid["width"]):
        for row in (0, grid["height"]):
            actual_col, actual_row = relative @ (col, row)
            if max(abs(actual_col - col), abs(actual_row - row)) > 1e-6:
                return False
    return True


def inventory(raw_root, spec):
    """Return a manifest or raise ValueError without writing output files."""
    root = Path(raw_root).resolve(strict=True)
    if not root.is_dir():
        raise ValueError("raw root must be a directory")
    release, bands, chips = spec["release"], spec["bands"], spec["chips"]
    if not isinstance(release, str) or not release.strip() or not bands or not chips:
        raise ValueError("release, band declarations and chips are required")
    records = {}
    for chip in chips:
        chip_id, event_id = chip["chip_id"], chip["event_id"]
        if any(not isinstance(value, str) or not value.strip() for value in (chip_id, event_id)):
            raise ValueError("chip_id and event_id must be nonempty strings")
        if chip_id in records:
            raise ValueError(f"duplicate chip ID: {chip_id}")
        paths = chip["products"]
        if paths.keys() != bands.keys():
            raise ValueError(f"{chip_id}: products must match the declared band groups")
        products = {}
        reference = None
        for name in sorted(bands):
            grid, products[name] = _inspect(root, paths[name], bands[name])
            if reference is None:
                reference = grid
            elif not _same_grid(reference, grid):
                raise ValueError(f"{chip_id}: grid mismatch for product {name}")
        records[chip_id] = {
            "chip_id": chip_id, "event_id": event_id, "grid": reference, "products": products
        }
    return {"release": release, "chips": [records[key] for key in sorted(records)]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-root", type=Path, required=True)
    parser.add_argument("--spec", type=Path, required=True)
    args = parser.parse_args()
    try:
        with args.spec.open(encoding="utf-8") as handle:
            manifest = inventory(args.raw_root, json.load(handle))
    except (ValueError, OSError, KeyError, TypeError, AttributeError) as exc:
        parser.exit(2, f"inventory failed: {exc}\n")
    print(json.dumps(manifest, indent=2, sort_keys=True, allow_nan=False))


if __name__ == "__main__":
    main()
