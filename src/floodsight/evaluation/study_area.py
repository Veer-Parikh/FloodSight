"""Summarize unique candidate floodwater area from fused study GeoTIFFs."""

import argparse
from collections import defaultdict
import json
from pathlib import Path

import numpy as np
import rasterio

from floodsight.data.labels import IGNORE
from floodsight.evaluation.area import Coverage, Grid, flood_area


def summarize(study):
    report = json.loads((study / "run.json").read_text(encoding="utf-8"))
    events = {}
    for fold in report["protocols"]["event_holdout"]["folds"]:
        coverage = Coverage()
        area = defaultdict(float)
        duplicates = 0
        chips = fold["variants"]["fused"]["chips"]
        for chip in sorted(chips):
            with rasterio.open(study / chips[chip]["raster"]) as raster:
                grid = Grid(raster.crs.to_string(), tuple(raster.transform)[:6],
                            raster.width, raster.height)
                predicted, target = raster.read()
            valid = target != IGNORE
            unique = coverage.claim(grid, valid)
            duplicates += int(np.count_nonzero(valid & ~unique))
            target[~unique] = IGNORE
            for key, value in flood_area(grid, target, predicted).items():
                area[key] += value
        events[fold["name"]] = {"chips": len(chips), "overlap_pixels_excluded": duplicates, **area}
    return {"study_run": report["run_id"], "model": "fused", "events": events}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("study", type=Path)
    args = parser.parse_args()
    (args.study / "event-area.json").write_text(
        json.dumps(summarize(args.study), indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
