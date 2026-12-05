"""Measure fixed focal U-Net policies on chips reserved after the first benchmark."""

import argparse
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

import joblib
import numpy as np
import torch
from torch.utils.data import DataLoader

from floodsight.data.inventory import inventory
from floodsight.evaluation.calibration import counts
from floodsight.evaluation.confirmation import _load, _windows
from floodsight.evaluation.contextual_study import _collect, _forecasts, _labels
from floodsight.evaluation.precision import predict
from floodsight.evaluation.precision_confirmation import _frozen_scores
from floodsight.evaluation.precision_study import MIN_PRECISION, MIN_RECALL
from floodsight.evaluation.retrain import _proba
from floodsight.evaluation.segmentation import metrics
from floodsight.evaluation.study import _hash, _write
from floodsight.models.unet import UNet
from floodsight.training.dataset import PatchDataset


def _log_odds(probability):
    clipped = np.clip(probability, 1e-6, 1 - 1e-6)
    return np.log(clipped) - np.log1p(-clipped)


def _inputs(run):
    manifest = _load(run / "run.json")
    path = run / "inventory.json"
    if _hash(path) != manifest["inventory_sha256"]:
        raise ValueError(f"changed inventory for {run.name}")
    return manifest, _load(path)


def _wide_scores(args, checked, ids, rows, event, config):
    decision = event["training"]
    path = args.retrain / event["name"] / decision["checkpoint"]
    if _hash(path) != decision["sha256"]:
        raise ValueError("changed focal checkpoint")
    fitted = torch.load(path, map_location="cpu", weights_only=True)
    bands = config["radar_bands"] + config["optical_bands"]
    if fitted["bands"] != bands:
        raise ValueError("focal model band order changed")
    model = UNet(len(bands), width=fitted["width"]).to(memory_format=torch.channels_last)
    model.load_state_dict(fitted["state"])
    windows = _windows(args.raw_root, checked, ids, config)
    stats = tuple(np.array(fitted[key], dtype=np.float32) for key in ("mean", "std"))
    batches = DataLoader(PatchDataset(windows, list(range(len(bands))), stats), batch_size=24)
    values = _proba(model, batches).reshape(len(windows), -1, 3)
    indexed = {(p.chip_id, p.row, p.col): score for p, score in zip(windows, values)}
    scores = np.concatenate([indexed.get((patch.chip_id, patch.row, patch.col),
                                         np.zeros((patch.target.size, 3), dtype=np.float32))
                             for row in rows for patch in row.target])
    return scores, fitted["rule"]["threshold"]


def run(args):
    wide, wide_inventory = _inputs(args.retrain)
    context, contextual_inventory = _inputs(args.contextual)
    baseline = _load(args.study / "run.json")
    children = {r["name"]: r for r in baseline["protocols"]["event_holdout"]["folds"]}
    config = baseline["config"]
    confirmation = _load(args.prior_confirmation)
    excluded = {row["chip_id"] for inv in (wide_inventory, contextual_inventory)
                for partition in ("development", "test") for row in inv[partition]}
    excluded.update(chip for row in confirmation["events"].values() for chip in row["test_chips"])
    checked = inventory(args.raw_root, _load(args.subset))
    groups = defaultdict(list)
    for chip in checked["chips"]:
        if chip["chip_id"] in excluded:
            raise ValueError(f"chip was used earlier: {chip['chip_id']}")
        groups[chip["event_id"]].append(chip)
    torch.set_num_threads(2)
    run_id = f"focal-confirm-{datetime.now(timezone.utc):%Y%m%dT%H%M%SZ}-{uuid4().hex[:8]}"
    output = args.output / run_id
    output.mkdir(parents=True)
    _write(output / "inventory.json", checked)
    totals, results = {}, {}
    for event, chips in sorted(groups.items()):
        wide_fold, tree_fold = wide["events"][event], context["events"][event]
        for fold in (wide_fold, tree_fold):
            if event in fold["training_events"] or event in fold["validation_events"]:
                raise ValueError(f"confirmation event already seen by model: {event}")
        ids = [chip["chip_id"] for chip in chips]
        rows = [_collect(args.raw_root, chip, None, False, 0) for chip in chips]
        target = _labels(rows)
        frozen = children[event]["variants"]["fused"]
        reference = _frozen_scores(args.raw_root, checked, ids, args.study, frozen, config, rows)
        wide_scores, threshold = _wide_scores(args, checked, ids, rows, {"name": event, **wide_fold}, config)
        tree_record = tree_fold["models"]["contextual"]
        path = args.contextual / event / tree_record["checkpoint"]
        if _hash(path) != tree_record["sha256"]:
            raise ValueError("changed contextual checkpoint")
        tree = _forecasts(joblib.load(path), "contextual", rows)
        operating_point = .5 if threshold is None else threshold
        conservative_threshold = operating_point / (operating_point + (1 - operating_point) / 1.25)
        joint = _log_odds(wide_scores[:, 2]) - _log_odds(operating_point) + _log_odds(tree[:, 2])
        decisions = {
            "frozen_argmax": reference.argmax(axis=1),
            "prior_equal_mean": ((reference + tree) / 2).argmax(axis=1),
            "focal_validated": predict(wide_scores, wide_scores[:, 2], threshold),
            "focal_higher_odds": predict(wide_scores, wide_scores[:, 2], conservative_threshold),
            "focal_context_joint": predict(tree, joint, 0),
        }
        evaluated = {}
        for name, values in decisions.items():
            matrix = counts(values, target)
            totals[name] = totals.get(name, np.zeros((3, 3), dtype=np.int64)) + matrix
            evaluated[name] = {"confusion": matrix.tolist(), "metrics": metrics(matrix)}
        results[event] = {"test_chips": ids, "focal_threshold": threshold,
                          "focal_higher_threshold": conservative_threshold, "evaluation": evaluated,
                          "checkpoint_sha256": {"frozen": frozen["checkpoint_sha256"], "contextual": tree_record["sha256"],
                                                "focal": wide_fold["training"]["sha256"]}}
        print(f"Confirmed focal policies for {event}", flush=True)
    baseline_iou = metrics(totals["frozen_argmax"])["classes"][2]["iou"]
    pooled = {}
    for name, matrix in totals.items():
        evaluated = metrics(matrix)
        flood = evaluated["classes"][2]
        pooled[name] = {"confusion": matrix.tolist(), "metrics": evaluated,
                        "passes_gate": flood["precision"] is not None and flood["precision"] >= MIN_PRECISION
                        and flood["recall"] >= MIN_RECALL and flood["iou"] >= baseline_iou}
    _write(output / "run.json", {"run_id": run_id, "events": results, "pooled": pooled,
                                 "gate": {"min_precision": MIN_PRECISION, "min_recall": MIN_RECALL,
                                          "min_iou": "matched frozen argmax IoU"},
                                 "inventory_sha256": _hash(output / "inventory.json"),
                                 "inputs_sha256": {key: _hash(getattr(args, key) / "run.json") for key in (
                                     "study", "retrain", "contextual")},
                                 "subset_sha256": _hash(args.subset),
                                 "prior_confirmation_sha256": _hash(args.prior_confirmation),
                                 "source_sha256": _hash(Path(__file__))})
    print(f"Completed {run_id}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for option in ("raw-root", "output", "subset", "contextual", "study", "retrain", "prior-confirmation"):
        parser.add_argument("--" + option, type=Path, required=True)
    run(parser.parse_args())


if __name__ == "__main__":
    main()
