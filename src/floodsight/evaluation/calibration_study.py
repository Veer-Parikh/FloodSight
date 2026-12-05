"""Run event-held-out logit tuning and flood-area sensitivity on fresh chips."""

import argparse
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

import numpy as np
import torch
from torch.utils.data import DataLoader

from floodsight.data.inventory import inventory
from floodsight.data.labels import IGNORE
from floodsight.evaluation.area import Coverage, Grid, _row_area_km2
from floodsight.evaluation.calibration import area_envelope, choose_margin, counts, fit_rule, predict
from floodsight.evaluation.confirmation import _load, _windows
from floodsight.evaluation.segmentation import metrics
from floodsight.evaluation.study import _hash, _write
from floodsight.models.unet import UNet
from floodsight.training.dataset import PatchDataset


def _checked_model(path, digest, config, bands):
    if _hash(path) != digest:
        raise ValueError(f"checkpoint does not match digest: {path}")
    checkpoint = torch.load(path, weights_only=True, map_location="cpu")
    if checkpoint["bands"] != bands or checkpoint["config"] != config:
        raise ValueError(f"checkpoint does not match experiment configuration: {path}")
    model = UNet(len(bands), width=config["width"])
    model.load_state_dict(checkpoint["model"])
    return model.eval(), (checkpoint["mean"], checkpoint["std"])


@torch.inference_mode()
def _logits(models, patches, stats, config):
    dataset = PatchDataset(patches, list(range(len(stats[0]))), stats)
    samples = DataLoader(dataset, batch_size=config["batch_size"])
    predictions = defaultdict(list)
    for images, _ in samples:
        for key, model in models.items():
            scores = model(images).movedim(1, -1).reshape(-1, 3).numpy()
            predictions[key].append(scores)
    return {key: np.concatenate(values) for key, values in predictions.items()}


def _valid_area(patches, manifest):
    by_chip = defaultdict(list)
    for index, patch in enumerate(patches):
        by_chip[patch.chip_id].append(index)
    footprints, weights = {}, {}
    seen = Coverage()
    for chip in sorted(manifest["chips"], key=lambda row: row["chip_id"]):
        chip_id = chip["chip_id"]
        grid = Grid(**chip["grid"])
        footprint = np.zeros(grid.shape, dtype=bool)
        for index in by_chip[chip_id]:
            patch = patches[index]
            height, width = patch.target.shape
            footprint[patch.row:patch.row + height, patch.col:patch.col + width] = patch.target != IGNORE
        footprints[chip_id] = seen.claim(grid, footprint)
        weights[chip_id] = _row_area_km2(grid)

    labels, pixel_km2 = [], []
    for patch in patches:
        height, width = patch.target.shape
        rows = slice(patch.row, patch.row + height)
        cols = slice(patch.col, patch.col + width)
        labels.append(np.where(footprints[patch.chip_id][rows, cols], patch.target, IGNORE).ravel())
        pixel_km2.append(np.broadcast_to(weights[patch.chip_id][rows, None], (height, width)).ravel())
    return np.concatenate(labels), np.concatenate(pixel_km2)


def _compare(models, history, fresh, spec, stats, config):
    validation_labels = np.concatenate([patch.target.ravel() for patch in history])
    validation_logits = _logits(models, history, stats, config)
    rule = fit_rule(validation_logits, validation_labels)
    valid = validation_labels != IGNORE
    _, validation_margin = predict(validation_logits[rule["model"]][valid], rule)
    rule["margin_cutoff"] = choose_margin(validation_margin)
    rule["validation_support"] = np.bincount(validation_labels[valid], minlength=3).tolist()
    checked = inventory(fresh["root"], spec)
    samples = _windows(fresh["root"], checked, sorted(fresh["ids"]), config)
    if not samples:
        raise ValueError("test fold has no samples in the fixed windows")
    test_logits = _logits(models, samples, stats, config)
    target, pixel_km2 = _valid_area(samples, checked)
    prediction, margin = predict(test_logits[rule["model"]], rule)
    predictions = {key: scores.argmax(axis=1) for key, scores in test_logits.items()}
    predictions["tuned"] = prediction
    matrices = {key: counts(classes, target) for key, classes in predictions.items()}
    tuned_area = _review(prediction, target, margin, rule["margin_cutoff"], pixel_km2)
    baseline_rule = {"offsets": [0, 0, 0]}
    _, base_validation_margin = predict(validation_logits["control"][valid], baseline_rule)
    base_threshold = choose_margin(base_validation_margin)
    base_prediction, base_margin = predict(test_logits["control"], baseline_rule)
    baseline_area = _review(base_prediction, target, base_margin, base_threshold, pixel_km2)
    baseline_area["margin_cutoff"] = base_threshold
    return checked, rule, matrices, {"tuned": tuned_area, "control": baseline_area}


def _review(prediction, target, margin, threshold, pixel_km2):
    valid = target != IGNORE
    retained = valid & (margin >= threshold)
    summary = area_envelope(prediction, target, margin, threshold, pixel_km2)
    summary["full_flood_km2"] = float(pixel_km2[valid & (prediction == 2)].sum())
    summary["full_error_rate"] = float((prediction[valid] != target[valid]).mean())
    summary["retained_error_rate"] = (
        float((prediction[retained] != target[retained]).mean()) if retained.any() else None
    )
    summary["reference_inside_range"] = (
        summary["classified_flood_km2"] <= summary["labeled_flood_km2"] <= summary["possible_flood_km2"]
    )
    return summary


def run(args):
    study_manifest = args.study / "run.json"
    study = _load(study_manifest)
    confirmation_manifest = args.confirmation / "run.json"
    confirmation = _load(confirmation_manifest)
    if confirmation["control_study_sha256"] != _hash(study_manifest):
        raise ValueError("confirmation belongs to a different Phase 3 study")
    original_path = args.study / "inventory.json"
    if _hash(original_path) != study["inventory_sha256"]:
        raise ValueError("prior inventory changed")
    original = _load(original_path)
    subset = _load(args.subset)
    historical = {chip["chip_id"]: chip["event_id"] for chip in original["chips"]}
    used = set(historical) | {chip for row in confirmation["events"].values() for chip in row["chips"]}
    selected = defaultdict(list)
    for chip in subset["chips"]:
        selected[chip["event_id"]].append(chip["chip_id"])
    distinct = {chip["chip_id"] for chip in subset["chips"]}
    if (set(selected) != set(confirmation["events"]) or any(len(ids) != 2 for ids in selected.values())
            or len(distinct) != len(subset["chips"]) or distinct & used):
        raise ValueError("expected two untouched chips per event")

    config = study["config"]
    torch.set_num_threads(config["threads"])
    torch.use_deterministic_algorithms(True)
    bands = config["radar_bands"] + config["optical_bands"]
    run_id = f"calibration-{datetime.now(timezone.utc):%Y%m%dT%H%M%SZ}-{uuid4().hex[:8]}"
    output = args.output / run_id
    output.mkdir(parents=True)
    results = {}
    totals = defaultdict(lambda: np.zeros((3, 3), dtype=np.int64))
    for fold in study["protocols"]["event_holdout"]["folds"]:
        event = fold["name"]
        if event in {historical[chip] for chip in fold["train"] + fold["validation"]}:
            raise ValueError(f"event {event} is not held out")
        control = fold["variants"]["fused"]
        candidate = confirmation["events"][event]["candidate_training"]
        checkpoints = {
            "control": (args.study / control["checkpoint"], control["checkpoint_sha256"]),
            "balanced": (args.confirmation / candidate["checkpoint"], candidate["checkpoint_sha256"]),
        }
        models = {}
        model_stats = {}
        for key, (path, digest) in checkpoints.items():
            models[key], model_stats[key] = _checked_model(path, digest, config, bands)
        if model_stats["control"] != model_stats["balanced"]:
            raise ValueError(f"training normalizations differ for {event}")
        stats = tuple(np.asarray(values, dtype=np.float32) for values in model_stats["control"])
        history = _windows(args.raw_root, original, fold["validation"], config)
        spec = {**subset, "chips": [row for row in subset["chips"] if row["event_id"] == event]}
        fresh = {"root": args.raw_root, "ids": selected[event]}
        checked, rule, matrices, area = _compare(models, history, fresh, spec, stats, config)
        inventory_path = output / f"{event}-inventory.json"
        _write(inventory_path, checked)
        evaluation = {}
        for key, matrix in matrices.items():
            totals[key] += matrix
            evaluation[key] = {"confusion": matrix.tolist(), "metrics": metrics(matrix)}
        result = {
            "test_chips": sorted(selected[event]), "calibration_chips": fold["validation"],
            "rule": rule, "metrics": evaluation, "area": area["tuned"], "control_area": area["control"],
            "inventory_sha256": _hash(inventory_path),
            "checkpoint_sha256": {key: digest for key, (_, digest) in checkpoints.items()},
        }
        results[event] = result
        _write(output / f"{event}.json", result)
        print(f"Completed held-out calibration fold: {event}", flush=True)
    report = {
        "run_id": run_id, "subset_sha256": _hash(args.subset),
        "study_sha256": _hash(study_manifest), "confirmation_sha256": _hash(confirmation_manifest),
        "events": results,
        "pooled": {name: {"confusion": matrix.tolist(), "metrics": metrics(matrix)}
                   for name, matrix in totals.items()},
        "source_sha256": {path.name: _hash(path) for path in (
            Path(__file__), Path(__file__).with_name("calibration.py"), Path(__file__).with_name("area.py")
        )},
    }
    _write(output / "run.json", report)
    print(f"Completed {run_id}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for option in ("raw-root", "study", "confirmation", "subset", "output"):
        parser.add_argument("--" + option, type=Path, required=True)
    run(parser.parse_args())


if __name__ == "__main__":
    main()
