"""Map a chip using aligned Sentinel-2 and same-platform RTC history features."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import rasterio

from floodsight.data.inventory import _same_grid
from floodsight.data.labels import IGNORE
from floodsight.data.temporal_pair import BANDS
from floodsight.evaluation.contextual import contextual_features


def predict_mask(model, radar, optical):
    supported = np.isfinite(radar[6]) & (radar[6] >= 2)
    currents = np.where(supported, radar[:2], np.nan)
    history = np.where(supported, radar[2:6], np.nan)
    features = contextual_features(currents, optical, history)
    valid = np.isfinite(features).all(axis=-1)
    target = np.full(valid.shape, IGNORE, dtype=np.uint8)
    if valid.any():
        target[valid] = model.predict(features[valid])
    return target


def _grid(raster):
    return {"crs": raster.crs.to_string(), "transform": list(raster.transform)[:6],
            "width": raster.width, "height": raster.height}


def _hash(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def run(args):
    import joblib

    release = json.loads(args.release.read_bytes())
    if not release.get("same_platform_only") or release["radar_bands"] != list(BANDS):
        raise ValueError("expected a same-platform RTC model manifest")
    checkpoint = args.release.parent / release["checkpoint"]
    if _hash(checkpoint) != release["checkpoint_sha256"]:
        raise ValueError("checkpoint differs from model manifest")
    model = joblib.load(checkpoint)
    with rasterio.open(args.rtc) as rtc, rasterio.open(args.optical) as optical:
        if rtc.crs is None or optical.crs is None or not _same_grid(_grid(rtc), _grid(optical)):
            raise ValueError("RTC and optical rasters must already share the same grid")
        if rtc.descriptions != BANDS or optical.count != 13:
            raise ValueError("expected seven RTC history bands and original 13-band Sentinel-2 ordering")
        radar_values = rtc.read(masked=True).astype(np.float32).filled(np.nan)
        optical_values = optical.read([4, 3, 2, 8, 12, 13], masked=True).astype(np.float32).filled(np.nan)
        grid = rtc.profile
    mask = predict_mask(model, radar_values, optical_values)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    if args.output.exists():
        raise FileExistsError("output path already exists")
    with rasterio.open(args.output, "w", **{**grid, "count": 1, "dtype": "uint8", "nodata": IGNORE}) as output:
        output.write(mask, 1)
        output.set_band_description(1, "flood_state")
    print(json.dumps({"event": "temporal_raster.complete", "scored_pixels": int((mask != IGNORE).sum()),
                      "class_pixels": {str(i): int((mask == i).sum()) for i in (0, 1, 2)},
                      "artifact_sha256": _hash(args.output)}))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("release", "rtc", "optical", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    run(parser.parse_args())


if __name__ == "__main__":
    main()
