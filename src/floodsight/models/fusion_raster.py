"""Export the fixed equal-weight radar-history and single-date model as a GeoTIFF."""

import argparse
from contextlib import ExitStack
import json
from pathlib import Path

import numpy as np
import rasterio

from floodsight.data.inventory import _same_grid
from floodsight.data.labels import IGNORE
from floodsight.data.temporal_pair import BANDS
from floodsight.evaluation.contextual import contextual_features
from floodsight.evaluation.fallback import relative_features, state_probabilities
from floodsight.models.temporal_raster import _grid, _hash


def map_chip(temporal_model, single_models, radar, optical, history):
    supported = np.isfinite(history[6]) & (history[6] >= 2)
    history = np.where(supported, history[:6], np.nan)
    temporal = contextual_features(history[:2], optical, history[2:])
    static = relative_features(radar, optical)
    valid = np.isfinite(temporal).all(axis=-1) & np.isfinite(static).all(axis=-1)
    result = np.full(valid.shape, IGNORE, dtype=np.uint8)
    if valid.any():
        temporal_scores = np.zeros((int(valid.sum()), 3), dtype=np.float32)
        temporal_scores[:, temporal_model.classes_] = temporal_model.predict_proba(temporal[valid])
        water, permanent = [model.predict_proba(static[valid])[:, 1] for model in single_models]
        result[valid] = ((temporal_scores + state_probabilities(water, permanent)) / 2).argmax(axis=1)
    return result


def _checkpoint(run_directory, relative, digest):
    import joblib

    root = run_directory.resolve()
    path = (root / relative).resolve()
    if not path.is_relative_to(root) or _hash(path) != digest:
        raise ValueError("checkpoint does not match the local run manifest")
    return joblib.load(path)


def run(args):
    temporal_run = json.loads(args.temporal.read_bytes())
    single_run = json.loads(args.single_date.read_bytes())
    temporal = temporal_run["events"][args.fold]
    static = single_run["events"][args.fold]
    training = set(temporal["training_events"]) | set(static["training_events"])
    validation = set(temporal["validation_events"]) | set(static["validation_events"])
    if args.fold in training | validation:
        raise ValueError("the named event appears in checkpoint fitting or validation")
    record = temporal["models"]["rtc_temporal"]
    temporal_model = _checkpoint(args.temporal.parent / args.fold, record["checkpoint"], record["sha256"])
    single_models = _checkpoint(args.single_date.parent, static["checkpoint"], static["sha256"])

    with ExitStack() as stack:
        rtc, radar, optical = (stack.enter_context(rasterio.open(getattr(args, name)))
                               for name in ("rtc", "radar", "optical"))
        if any(source.crs is None for source in (rtc, radar, optical)) or any(
                not _same_grid(_grid(rtc), _grid(source)) for source in (radar, optical)):
            raise ValueError("all products must share the same grid")
        if rtc.descriptions != BANDS or radar.count != 2 or optical.count != 13:
            raise ValueError("expected seven RTC history bands and the Sen1Floods11 VV/VH and optical ordering")
        radar_values = radar.read(masked=True).astype(np.float32).filled(np.nan)
        optical_values = optical.read([4, 3, 2, 8, 12, 13], masked=True).astype(np.float32).filled(np.nan)
        history = rtc.read(masked=True).astype(np.float32).filled(np.nan)
        profile = rtc.profile
    mask = map_chip(temporal_model, single_models, radar_values, optical_values, history)
    sidecar = args.output.with_suffix(".json")
    if args.output.suffix.lower() not in (".tif", ".tiff") or args.output.exists() or sidecar.exists():
        raise ValueError("expected a new output GeoTIFF and unused JSON sidecar")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with rasterio.open(args.output, "w", **{**profile, "count": 1, "dtype": "uint8", "nodata": IGNORE}) as output:
        output.write(mask, 1)
        output.set_band_description(1, "flood_state")
    report = {"policy": "equal_mean", "fold": args.fold,
              "training_events": sorted(training), "validation_events": sorted(validation),
              "checkpoint_sha256": {"temporal": record["sha256"], "single_date": static["sha256"]},
              "source_sha256": _hash(Path(__file__)),
              "inputs_sha256": {name: _hash(getattr(args, name)) for name in ("radar", "optical", "rtc")},
              "artifact_sha256": _hash(args.output), "scored_pixels": int((mask != IGNORE).sum()),
              "class_pixels": {str(i): int((mask == i).sum()) for i in range(3)}}
    sidecar.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({"event": "fusion_raster.complete", **report}))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("rtc", "radar", "optical", "temporal", "single-date", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--fold", required=True)
    run(parser.parse_args())


if __name__ == "__main__":
    main()
