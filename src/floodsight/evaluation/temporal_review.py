"""Export where earlier radar changes a held-out flood map and by how much."""

import argparse
from pathlib import Path

import numpy as np
import rasterio
from rasterio.transform import Affine

from floodsight.data.labels import IGNORE
from floodsight.evaluation.area import Grid, _row_area_km2
from floodsight.evaluation.calibration import counts
from floodsight.evaluation.confirmation import _load
from floodsight.evaluation.precision import predict
from floodsight.evaluation.study import _hash, _write


CHANGE_CLASSES = ("both_nonflood", "both_flood", "added_by_history", "removed_by_history")


def change_map(static, temporal, valid):
    change = np.select([(static == 2) & (temporal == 2), temporal == 2, static == 2], [1, 2, 3], default=0)
    return np.where(valid, change, IGNORE).astype(np.uint8)


def run(args):
    import joblib

    from floodsight.evaluation.contextual_study import _collect, _forecasts, _labels

    manifest_path = args.study / "run.json"
    study = _load(manifest_path)
    pairs_path = args.pairs / "pairs.json"
    if _hash(pairs_path) != study["inputs_sha256"]["pairs"]:
        raise ValueError("RTC acquisition does not match the study inputs")
    source = _load(pairs_path)
    inventory_path = args.pairs / "inventory.json"
    if _hash(inventory_path) != source["inventory_sha256"]:
        raise ValueError("RTC inventory has changed")
    chip = next(row for row in _load(inventory_path)["chips"] if row["chip_id"] == args.chip)
    event = chip["event_id"]
    fold = study["events"][event]
    if args.chip not in fold["test_chips"]:
        raise ValueError("review chip must be in the recorded test fold")
    samples = _collect(args.raw_root, chip, (args.pairs, source["chips"][args.chip]), False, 0)
    labels = _labels([samples])
    valid = labels != IGNORE
    predictions = {}
    for model_name in ("rtc_static", "rtc_temporal"):
        model = fold["models"][model_name]
        checkpoint = args.study / event / model["checkpoint"]
        if _hash(checkpoint) != model["sha256"]:
            raise ValueError(f"checkpoint has changed: {model_name}")
        scores = _forecasts(joblib.load(checkpoint), model_name, [samples])
        threshold = model["selection"]["threshold"] if args.policy == "precision" else None
        predictions[model_name] = predict(scores, scores[:, 2], threshold)
    static, temporal = predictions["rtc_static"], predictions["rtc_temporal"]
    changed = change_map(static, temporal, valid)
    grid = Grid(**chip["grid"])
    planes = np.full((4, *grid.shape), IGNORE, dtype=np.uint8)
    values = np.stack((np.where(valid, static, IGNORE), np.where(valid, temporal, IGNORE), changed, labels))
    offset = 0
    for patch in samples.target:
        height, width = patch.target.shape
        count = height * width
        planes[:, patch.row:patch.row + height, patch.col:patch.col + width] = (
            values[:, offset:offset + count].reshape(4, height, width)
        )
        offset += count
    weights = np.broadcast_to(_row_area_km2(grid)[:, None], grid.shape)
    args.output.mkdir(parents=True, exist_ok=True)
    output_path = args.output / f"{args.chip}-history-review.tif"
    with rasterio.open(output_path, "w", driver="GTiff", dtype="uint8", count=4,
                       height=grid.height, width=grid.width, crs=grid.crs,
                       transform=Affine(*grid.transform), nodata=IGNORE, compress="deflate") as raster:
        raster.write(planes)
        raster.descriptions = ("single_date", "radar_history", "flood_decision_change", "reference")
    areas = {label: float(weights[planes[2] == code].sum()) for code, label in enumerate(CHANGE_CLASSES)}
    _write(args.output / f"{args.chip}-history-review.json", {
        "chip_id": args.chip, "event": event, "run_id": study["run_id"], "study_sha256": _hash(manifest_path),
        "policy": args.policy, "source_sha256": _hash(Path(__file__)),
        "pairs_sha256": _hash(pairs_path), "artifact": output_path.name, "artifact_sha256": _hash(output_path),
        "change_codes": {code: label for code, label in enumerate(CHANGE_CLASSES)}, "area_km2": areas,
        "evaluation_pixels": int(valid.sum()), "evaluable_km2": sum(areas.values()),
        "confusion": {name: counts(prediction, labels).tolist() for name, prediction in predictions.items()},
        "current_rtc": source["chips"][args.chip]["current"]["item_id"],
        "earlier_rtc": [row["item_id"] for row in source["chips"][args.chip]["earlier"]],
    })
    print(f"Exported history review for {args.chip} on {int(valid.sum())} paired pixels")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for option in ("raw-root", "pairs", "study", "output"):
        parser.add_argument("--" + option, type=Path, required=True)
    parser.add_argument("--chip", required=True)
    parser.add_argument("--policy", choices=("argmax", "precision"), default="argmax")
    run(parser.parse_args())


if __name__ == "__main__":
    main()
