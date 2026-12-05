"""Evaluate the frozen U-Net and validation-selected flood rules on untouched chips."""

import argparse
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

import numpy as np
import torch
from torch.utils.data import DataLoader

from floodsight.data.inventory import inventory
from floodsight.evaluation.calibration import counts
from floodsight.evaluation.calibration_study import _checked_model, _valid_area
from floodsight.evaluation.confirmation import _load, _windows
from floodsight.evaluation.precision import fit_operating_point, predict
from floodsight.evaluation.segmentation import metrics
from floodsight.evaluation.study import _hash, _write
from floodsight.training.dataset import PatchDataset


MIN_PRECISION = .75
MIN_RECALL = .65
MODALITIES = ("fused", "radar", "optical", "no_swir")


@torch.inference_mode()
def probabilities(study_root, fold, config, patches):
    groups = {"radar": config["radar_bands"], "optical": config["optical_bands"]}
    all_bands = groups["radar"] + groups["optical"]
    groups.update(fused=all_bands, no_swir=all_bands[:-2])
    result = {}
    for name, bands in groups.items():
        record = fold["variants"][name]
        model, stats = _checked_model(study_root / record["checkpoint"],
                                     record["checkpoint_sha256"], config, bands)
        channels = [all_bands.index(band) for band in bands]
        stats = tuple(np.asarray(values, dtype=np.float32) for values in stats)
        batches = DataLoader(PatchDataset(patches, channels, stats), batch_size=config["batch_size"])
        result[name] = np.concatenate([
            model(images).softmax(dim=1).movedim(1, -1).reshape(-1, 3).numpy()
            for images, _ in batches
        ])
    return result


def flood_scores(predictions):
    fused, radar, optical, no_swir = (predictions[name][:, 2] for name in MODALITIES)
    return {"reference": fused, "fused_radar_mean": (fused + radar) / 2,
            "fused_no_swir_mean": (fused + no_swir) / 2,
            "all_mean": (fused + radar + optical + no_swir) / 4}


def run(args):
    study_path = args.study / "run.json"
    historical_path = args.study / "inventory.json"
    study = _load(study_path)
    if _hash(historical_path) != study["inventory_sha256"]:
        raise ValueError("training inventory has changed")
    historical = _load(historical_path)
    original_events = {row["chip_id"]: row["event_id"] for row in historical["chips"]}
    excluded = set(original_events)
    for path in args.prior:
        excluded.update(row["chip_id"] for row in _load(path)["chips"])
    checked = inventory(args.raw_root, _load(args.subset))
    fresh = defaultdict(list)
    for row in checked["chips"]:
        fresh[row["event_id"]].append(row)
        if row["chip_id"] in excluded:
            raise ValueError(f"test chip used in a prior study: {row['chip_id']}")
    folds = study["protocols"]["event_holdout"]["folds"]
    if set(fresh) != {fold["name"] for fold in folds} or any(len(rows) != 4 for rows in fresh.values()):
        raise ValueError("evaluation requires four untouched chips per event")
    config = study["config"]
    torch.set_num_threads(config["threads"])
    torch.use_deterministic_algorithms(True)
    run_id = f"precision-{datetime.now(timezone.utc):%Y%m%dT%H%M%SZ}-{uuid4().hex[:8]}"
    output = args.output / run_id
    output.mkdir(parents=True)
    _write(output / "inventory.json", checked)
    results = {}
    pooled = defaultdict(lambda: np.zeros((3, 3), dtype=np.int64))
    for fold in folds:
        event = fold["name"]
        if any(original_events[chip] == event for chip in fold["train"] + fold["validation"]):
            raise ValueError(f"held-out event appears in training or validation: {event}")
        inner = _windows(args.raw_root, historical, fold["validation"], config)
        inner_target = _valid_area(inner, {"chips": [row for row in historical["chips"]
                                                    if row["chip_id"] in fold["validation"]]})[0]
        inner_scores = flood_scores(probabilities(args.study, fold, config, inner))
        rules = {"threshold": fit_operating_point({"reference": inner_scores["reference"]},
                                                  inner_target, MIN_PRECISION, MIN_RECALL),
                 "ensemble": fit_operating_point(inner_scores, inner_target, MIN_PRECISION, MIN_RECALL)}
        rows = fresh[event]
        ids = [row["chip_id"] for row in rows]
        patches = _windows(args.raw_root, checked, ids, config)
        target = _valid_area(patches, {"chips": rows})[0]
        test = probabilities(args.study, fold, config, patches)
        scores = flood_scores(test)
        predictions = {"frozen_argmax": test["fused"].argmax(axis=1)}
        predictions.update({name: predict(test["fused"], scores[rule["model"]], rule["threshold"])
                            for name, rule in rules.items()})
        evaluation = {}
        for name, prediction in predictions.items():
            matrix = counts(prediction, target)
            pooled[name] += matrix
            evaluation[name] = {"confusion": matrix.tolist(), "metrics": metrics(matrix)}
        results[event] = {"test_chips": ids, "train_chips": fold["train"],
                          "validation_chips": fold["validation"], "rules": rules, "evaluation": evaluation,
                          "checkpoint_sha256": {key: fold["variants"][key]["checkpoint_sha256"]
                                                for key in MODALITIES}}
        print(f"Completed precision fold {event}", flush=True)
    reference = metrics(pooled["frozen_argmax"])["classes"][2]["iou"]
    totals = {}
    for name, matrix in pooled.items():
        evaluated = metrics(matrix)
        flood = evaluated["classes"][2]
        totals[name] = {"confusion": matrix.tolist(), "metrics": evaluated,
                        "passes_gate": flood["precision"] is not None
                        and flood["precision"] >= MIN_PRECISION and flood["recall"] >= MIN_RECALL
                        and flood["iou"] >= reference}
    report = {"run_id": run_id, "events": results, "pooled": totals,
              "gate": {"min_precision": MIN_PRECISION, "min_recall": MIN_RECALL,
                       "min_iou": "matched frozen argmax IoU"},
              "study_sha256": _hash(study_path), "inventory_sha256": _hash(output / "inventory.json"),
              "subset_sha256": _hash(args.subset),
              "prior_subset_sha256": {path.name: _hash(path) for path in args.prior},
              "source_sha256": {path.name: _hash(path) for path in (
                  Path(__file__), Path(__file__).with_name("precision.py"))}}
    _write(output / "run.json", report)
    print(f"Completed {run_id}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for option in ("raw-root", "study", "subset", "output"):
        parser.add_argument("--" + option, type=Path, required=True)
    parser.add_argument("--prior", type=Path, nargs="+", required=True)
    run(parser.parse_args())


if __name__ == "__main__":
    main()
