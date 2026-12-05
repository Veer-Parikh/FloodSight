"""Export the control model's frozen review decisions as local GeoTIFFs."""

import argparse
import json
from pathlib import Path

import numpy as np
import rasterio
from rasterio.transform import Affine
import torch

from floodsight.data.labels import IGNORE
from floodsight.evaluation.calibration import predict
from floodsight.evaluation.calibration_study import _checked_model, _logits, _valid_area
from floodsight.evaluation.confirmation import _load, _windows
from floodsight.evaluation.study import _hash


def export(study, calibration, raw_root, output):
    manifest = study / "run.json"
    old = _load(manifest)
    run = _load(calibration / "run.json")
    if _hash(manifest) != run["study_sha256"]:
        raise ValueError("Phase 3 study differs from the frozen review run")
    config = old["config"]
    bands = config["radar_bands"] + config["optical_bands"]
    controls = {fold["name"]: fold["variants"]["fused"]
                for fold in old["protocols"]["event_holdout"]["folds"]}
    torch.set_num_threads(config["threads"])
    torch.use_deterministic_algorithms(True)
    output.mkdir(parents=True, exist_ok=True)
    for event, row in run["events"].items():
        reference = controls[event]
        model, stats = _checked_model(study / reference["checkpoint"], row["checkpoint_sha256"]["control"],
                                      config, bands)
        stats = tuple(np.asarray(values, dtype=np.float32) for values in stats)
        inventory_path = calibration / f"{event}-inventory.json"
        if _hash(inventory_path) != row["inventory_sha256"]:
            raise ValueError(f"fresh inventory digest changed for {event}")
        checked = _load(inventory_path)
        patches = _windows(raw_root, checked, row["test_chips"], config)
        labels, _ = _valid_area(patches, checked)
        scores = _logits({"control": model}, patches, stats, config)["control"]
        predicted, margins = predict(scores, {"offsets": [0, 0, 0]})
        valid = labels != IGNORE
        kept = valid & (margins >= row["control_area"]["margin_cutoff"])
        expected = row["control_area"]
        if (int(valid.sum()), int(kept.sum())) != (expected["evaluable_pixels"], expected["retained_pixels"]):
            raise ValueError(f"replayed footprint differs for {event}")
        masks = {
            chip["chip_id"]: np.full((3, chip["grid"]["height"], chip["grid"]["width"]), IGNORE, dtype=np.uint8)
            for chip in checked["chips"]
        }
        offset = 0
        for patch in patches:
            height, width = patch.target.shape
            segment = slice(offset, offset + height * width)
            region = np.s_[:, patch.row:patch.row+height, patch.col:patch.col+width]
            scored = valid[segment]
            masks[patch.chip_id][region] = np.stack([
                np.where(scored, predicted[segment], IGNORE),
                labels[segment],
                np.where(scored, ~kept[segment], IGNORE),
            ]).reshape(3, height, width)
            offset = segment.stop
        for chip in checked["chips"]:
            grid = chip["grid"]
            path = output / (chip["chip_id"] + ".tif")
            with rasterio.open(
                path, "w", driver="GTiff", count=3, dtype="uint8", nodata=IGNORE,
                width=grid["width"], height=grid["height"], crs=grid["crs"],
                transform=Affine(*grid["transform"]), compress="deflate",
            ) as raster:
                raster.write(masks[chip["chip_id"]])
                raster.descriptions = ("control_prediction", "proxy_target", "review_required")
        print(json.dumps({"event": "review.export", "held_out": event, "chips": len(masks)}), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("study", "calibration", "raw-root", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    export(args.study, args.calibration, args.raw_root, args.output)


if __name__ == "__main__":
    main()
