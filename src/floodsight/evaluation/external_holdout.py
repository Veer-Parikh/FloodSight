"""Score frozen flood masks on aligned, independently labeled chips."""

import argparse
from collections import defaultdict
from datetime import datetime, timezone
from itertools import chain
from pathlib import Path

import numpy as np

from floodsight.data.inventory import inventory
from floodsight.data.labels import IGNORE
from floodsight.evaluation.area import Coverage, Grid, _row_area_km2
from floodsight.evaluation.calibration import counts
from floodsight.evaluation.confirmation import _load
from floodsight.evaluation.segmentation import metrics
from floodsight.evaluation.study import _hash, _write
from floodsight.training.dataset import _read


def validate_event_ids(events, excluded):
    known = {value.strip().casefold() for value in excluded}
    overlap = {value for value in events if value.strip().casefold() in known}
    if overlap:
        raise ValueError(f"external evaluation overlaps a previously known event: {', '.join(sorted(overlap))}")


def _record(matrix):
    return {"confusion": matrix.tolist(), "metrics": metrics(matrix)}


def score_event(samples):
    """Measure all methods on the same footprint, recording missing coverage separately."""
    iterator = iter(samples)
    first = next(iterator)
    totals = {name: np.zeros((3, 3), dtype=np.int64) for name in first[2]}
    label_coverage, shared_coverage = Coverage(), Coverage()
    labeled_pixels = evaluated_pixels = 0
    labeled_km2 = evaluated_km2 = 0.
    classes = (0, 1, 2, IGNORE)
    for grid, target, predictions in chain([first], iterator):
        if predictions.keys() != totals.keys():
            raise ValueError("prediction methods must be the same for all chips")
        if any(values.shape != grid.shape for values in (target, *predictions.values())):
            raise ValueError("all masks must share the chip grid")
        if any(not np.isin(values, classes).all() for values in (target, *predictions.values())):
            raise ValueError("every mask must contain only the documented class codes")
        labels = target != IGNORE
        shared = labels & np.logical_and.reduce([mask != IGNORE for mask in predictions.values()])
        unique_labels = label_coverage.claim(grid, labels)
        unique_shared = shared_coverage.claim(grid, shared)
        pixel_area = _row_area_km2(grid)
        labeled_pixels += int(unique_labels.sum())
        evaluated_pixels += int(unique_shared.sum())
        labeled_km2 += float(unique_labels.sum(axis=1) @ pixel_area)
        evaluated_km2 += float(unique_shared.sum(axis=1) @ pixel_area)
        target_scored = np.where(unique_shared, target, IGNORE).astype(np.uint8)
        for method, predicted in predictions.items():
            totals[method] += counts(predicted.astype(np.uint8), target_scored)
    return {"labeled_pixels": labeled_pixels, "evaluated_pixels": evaluated_pixels,
            "coverage": evaluated_pixels / labeled_pixels if labeled_pixels else None,
            "labeled_km2": labeled_km2, "evaluated_km2": evaluated_km2,
            "models": {method: _record(matrix) for method, matrix in totals.items()}}


def _masks(root, chips):
    for chip in chips:
        masks = {name: _read(root, product, ["class"])[0].astype(np.float32).filled(IGNORE)
                 for name, product in chip["products"].items()}
        target = masks.pop("reference")
        yield Grid(**chip["grid"]), target, masks


def run(args):
    spec = _load(args.spec)
    model_names = {name for name, _ in args.model}
    if len(model_names) != len(args.model) or "reference" in model_names:
        raise ValueError("model names must be unique and cannot use 'reference'")
    if spec["bands"] != {name: ["class"] for name in model_names | {"reference"}}:
        raise ValueError("specification must declare a class band for reference and each model")
    original = _load(args.known_subset)
    if spec["release"] == original["release"]:
        raise ValueError("external labels must come from a different release")
    excluded = {row["event_id"] for row in original["chips"]}
    releases = {}
    for name, path in args.model:
        release = _load(Path(path))
        excluded.update(release["training_events"])
        excluded.update(release.get("validation_events", ()))
        releases[name] = {"manifest_sha256": _hash(Path(path)), "checkpoint_sha256": release["checkpoint_sha256"]}
    validate_event_ids([row["event_id"] for row in spec["chips"]], excluded)

    checked = inventory(args.raw_root, spec)
    grouped = defaultdict(list)
    for chip in checked["chips"]:
        grouped[chip["event_id"]].append(chip)
    args.output.mkdir(parents=True, exist_ok=False)
    inventory_path = args.output / "inventory.json"
    _write(inventory_path, checked)
    events, totals = {}, {name: np.zeros((3, 3), dtype=np.int64) for name in model_names}
    for event, chips in sorted(grouped.items()):
        summary = score_event(_masks(args.raw_root, chips))
        summary["chips"] = [row["chip_id"] for row in chips]
        for name, matrix in totals.items():
            matrix += np.asarray(summary["models"][name]["confusion"])
        events[event] = summary
    labeled = sum(event["labeled_pixels"] for event in events.values())
    evaluated = sum(event["evaluated_pixels"] for event in events.values())
    _write(args.output / "run.json", {"utc": datetime.now(timezone.utc).isoformat(), "release": checked["release"],
                                     "input_spec_sha256": _hash(args.spec), "inventory_sha256": _hash(inventory_path),
                                     "known_subset_sha256": _hash(args.known_subset), "model_manifests": releases,
                                     "events": events, "pooled": {
                                         "labeled_pixels": labeled, "evaluated_pixels": evaluated,
                                         "coverage": evaluated / labeled if labeled else None,
                                         "models": {name: _record(matrix) for name, matrix in totals.items()}}})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("raw-root", "spec", "output", "known-subset"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--model", action="append", nargs=2, metavar=("NAME", "RELEASE_JSON"), required=True)
    run(parser.parse_args())


if __name__ == "__main__":
    main()
