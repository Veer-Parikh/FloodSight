"""Export local, read-only case previews for the Phase 3 demo."""

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image
import rasterio

from floodsight.baselines.phase1 import _display
from floodsight.data.labels import IGNORE
from floodsight.evaluation.area import Grid, flood_area
from floodsight.training.dataset import _read


def select_cases(rows, count=5):
    eligible = [row for row in rows if row["metrics"]["classes"][2]["support"] > 0]
    ranked = sorted(eligible, key=lambda row: (row["metrics"]["classes"][2]["iou"], row["chip_id"]))
    if len(ranked) < count * 2:
        raise ValueError("insufficient cases with candidate floodwater for a disjoint gallery")
    return [("High IoU", row) for row in reversed(ranked[-count:])] + [
        ("Low IoU", row) for row in ranked[:count]
    ]


def _overlay(image, mask):
    result = image.copy()
    for code, color in ((1, (0, 209, 193)), (2, (63, 149, 255)), (IGNORE, (66, 72, 82))):
        active = mask == code
        result[active] = image[active] * 0.3 + np.asarray(color) * 0.7
    return result


def generate(run_dir, root):
    run = json.loads((run_dir / "run.json").read_text(encoding="utf-8"))
    inventory = json.loads((run_dir / "inventory.json").read_text(encoding="utf-8"))
    chips = {entry["chip_id"]: entry for entry in inventory["chips"]}
    rows = [
        {"chip_id": chip_id, **row}
        for fold in run["protocols"]["event_holdout"]["folds"]
        for chip_id, row in fold["variants"]["fused"]["chips"].items()
    ]
    destination = run_dir / "gallery"
    destination.mkdir(exist_ok=True)
    cases = []
    for group, row in select_cases(rows):
        chip = chips[row["chip_id"]]
        grid = Grid(**chip["grid"])
        products = chip["products"]
        radar = _display(_read(root, products["radar"], ["VH"]))[0]
        rgb = _display(_read(root, products["optical"], ["B4", "B3", "B2"])).transpose(1, 2, 0)
        with rasterio.open(run_dir / row["raster"]) as dataset:
            pred, target = dataset.read()
        error = (rgb * 0.45).astype(np.uint8)
        valid = target != IGNORE
        error[~valid] = (66, 72, 82)
        error[valid & (pred == 2) & (target == 2)] = (59, 164, 113)
        error[valid & (pred == 2) & (target != 2)] = (242, 169, 61)
        error[valid & (pred != 2) & (target == 2)] = (216, 94, 146)
        previews = {"rgb": rgb, "vh": radar, "prediction": _overlay(rgb, pred),
                    "reference": _overlay(rgb, target), "error": error}
        paths = {}
        for key, pixels in previews.items():
            filename = f"{chip['chip_id']}-{key}.png"
            Image.fromarray(pixels).save(destination / filename)
            paths[key] = filename
        cases.append({
            "chip_id": chip["chip_id"], "event": chip["event_id"], "group": group, "files": paths,
            "flood_iou": row["metrics"]["classes"][2]["iou"], **flood_area(grid, target, pred),
        })
    (destination / "cases.json").write_text(
        json.dumps({"study_run": run["run_id"], "cases": cases}, indent=2) + "\n", encoding="utf-8"
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study", type=Path, required=True)
    parser.add_argument("--raw-root", type=Path, required=True)
    args = parser.parse_args()
    generate(args.study, args.raw_root)


if __name__ == "__main__":
    main()
