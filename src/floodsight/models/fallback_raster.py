"""Map a single-date radar and optical chip with a frozen fallback fold."""

import argparse
import json
from pathlib import Path

import numpy as np
import rasterio

from floodsight.data.inventory import _same_grid
from floodsight.data.labels import IGNORE
from floodsight.evaluation.fallback import relative_features, state_probabilities
from floodsight.evaluation.precision import predict
from floodsight.models.temporal_raster import _grid, _hash


def predict_mask(models, radar, optical, threshold):
    features = relative_features(radar, optical)
    valid = np.isfinite(features).all(axis=-1)
    result = np.full(valid.shape, IGNORE, dtype=np.uint8)
    if valid.any():
        water, permanent = [model.predict_proba(features[valid])[:, 1] for model in models]
        scores = state_probabilities(water, permanent)
        result[valid] = predict(scores, scores[:, 2], threshold)
    return result


def run(args):
    import joblib

    study = json.loads(args.study.read_bytes())
    fold = study["events"][args.fold]
    root = args.study.parent.resolve()
    checkpoint = (root / fold["checkpoint"]).resolve()
    if not checkpoint.is_relative_to(root) or _hash(checkpoint) != fold["sha256"]:
        raise ValueError("fallback checkpoint does not match the local study")
    models = joblib.load(checkpoint)
    with rasterio.open(args.radar) as radar, rasterio.open(args.optical) as optical:
        if radar.crs is None or optical.crs is None or not _same_grid(_grid(radar), _grid(optical)):
            raise ValueError("radar and optical products must share the same grid")
        if radar.count != 2 or optical.count != 13:
            raise ValueError("expected Sentinel-1 VV/VH and the original 13-band Sentinel-2 order")
        radar_values = radar.read(masked=True).astype(np.float32).filled(np.nan)
        optical_values = optical.read([4, 3, 2, 8, 12, 13], masked=True).astype(np.float32).filled(np.nan)
        grid = radar.profile
    threshold = fold["rule"]["threshold"]
    mask = predict_mask(models, radar_values, optical_values, threshold)
    lineage = args.output.with_suffix(".json")
    if args.output.suffix.lower() not in (".tif", ".tiff") or args.output.exists() or lineage.exists():
        raise ValueError("output must be a new GeoTIFF with an unused JSON sidecar path")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with rasterio.open(args.output, "w", **{**grid, "count": 1, "dtype": "uint8", "nodata": IGNORE}) as output:
        output.write(mask, 1)
        output.set_band_description(1, "flood_state")
    report = {"run_id": study["run_id"], "fold": args.fold, "training_events": fold["training_events"],
              "validation_events": fold["validation_events"], "threshold": threshold,
              "study_sha256": _hash(args.study), "checkpoint_sha256": fold["sha256"],
              "inputs_sha256": {name: _hash(getattr(args, name)) for name in ("radar", "optical")},
              "artifact_sha256": _hash(args.output), "scored_pixels": int((mask != IGNORE).sum()),
              "class_pixels": {str(i): int((mask == i).sum()) for i in (0, 1, 2)}}
    lineage.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({"event": "fallback_raster.complete", **report}))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("study", "radar", "optical", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--fold", required=True)
    run(parser.parse_args())


if __name__ == "__main__":
    main()
