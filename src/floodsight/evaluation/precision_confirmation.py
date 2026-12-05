"""Confirm fixed spatial-feature and fusion policies on a separate set of chips."""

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
from floodsight.evaluation.calibration_study import _checked_model
from floodsight.evaluation.confirmation import _load, _windows
from floodsight.evaluation.contextual_study import _collect, _forecasts, _labels
from floodsight.evaluation.precision_study import MIN_PRECISION, MIN_RECALL
from floodsight.evaluation.segmentation import metrics
from floodsight.evaluation.study import _hash, _write
from floodsight.training.dataset import PatchDataset


@torch.inference_mode()
def _frozen_scores(root, checked, ids, study, record, config, rows):
    bands = config["radar_bands"] + config["optical_bands"]
    model, normalization = _checked_model(study / record["checkpoint"],
                                          record["checkpoint_sha256"], config, bands)
    patches = _windows(root, checked, ids, config)
    stats = tuple(np.asarray(values, dtype=np.float32) for values in normalization)
    dataset = PatchDataset(patches, list(range(len(bands))), stats)
    loader = DataLoader(dataset, batch_size=config["batch_size"])
    scores = np.concatenate([model(images).softmax(dim=1).movedim(1, -1).numpy()
                             for images, _ in loader])
    indexed = {(patch.chip_id, patch.row, patch.col): forecast for patch, forecast in zip(patches, scores)}
    return np.concatenate([
        indexed.get((patch.chip_id, patch.row, patch.col),
                    np.zeros((*patch.target.shape, 3), dtype=np.float32)).reshape(-1, 3)
        for row in rows for patch in row.target
    ])


def run(args):
    candidate_path = args.contextual / "run.json"
    candidate = _load(candidate_path)
    candidate_inventory = args.contextual / "inventory.json"
    if _hash(candidate_inventory) != candidate["inventory_sha256"]:
        raise ValueError("contextual inventory changed")
    study_path = args.study / "run.json"
    study = _load(study_path)
    folds = {fold["name"]: fold for fold in study["protocols"]["event_holdout"]["folds"]}
    split = _load(candidate_inventory)
    seen = {row["chip_id"] for key in ("development", "test") for row in split[key]}
    checked = inventory(args.raw_root, _load(args.subset))
    groups = defaultdict(list)
    for chip in checked["chips"]:
        if chip["chip_id"] in seen:
            raise ValueError(f"confirmation chip was used previously: {chip['chip_id']}")
        groups[chip["event_id"]].append(chip)
    if not groups.keys() <= candidate["events"].keys():
        raise ValueError("no contextual checkpoint for a test event")
    torch.set_num_threads(args.threads)
    run_id = f"precision-confirm-{datetime.now(timezone.utc):%Y%m%dT%H%M%SZ}-{uuid4().hex[:8]}"
    output = args.output / run_id
    output.mkdir(parents=True)
    _write(output / "inventory.json", checked)
    events, totals = {}, {}
    for event, chips in sorted(groups.items()):
        used = candidate["events"][event]
        if event in used["training_events"] or event in used["validation_events"]:
            raise ValueError(f"confirmation event leaked into training or validation: {event}")
        record = used["models"]["contextual"]
        checkpoint = args.contextual / event / record["checkpoint"]
        if _hash(checkpoint) != record["sha256"]:
            raise ValueError(f"contextual checkpoint changed for {event}")
        contextual = joblib.load(checkpoint)
        ids = [chip["chip_id"] for chip in chips]
        rows = [_collect(args.raw_root, chip, None, False, 0) for chip in chips]
        target = _labels(rows)
        control = folds[event]["variants"]["fused"]
        baseline = _frozen_scores(args.raw_root, checked, ids, args.study, control, study["config"], rows)
        scored = _forecasts(contextual, "contextual", rows)
        baseline_class, contextual_class = baseline.argmax(axis=1), scored.argmax(axis=1)
        mean = (baseline + scored) / 2
        predictions = {"frozen_argmax": baseline_class, "contextual_argmax": contextual_class,
                       "equal_probability_mean": mean.argmax(axis=1),
                       "contextual_0_5": np.where(scored[:, 2] >= .5, 2, scored[:, :2].argmax(axis=1))}
        evaluation = {}
        for name, values in predictions.items():
            matrix = counts(values, target)
            totals[name] = totals.get(name, np.zeros((3, 3), dtype=np.int64)) + matrix
            evaluation[name] = {"confusion": matrix.tolist(), "metrics": metrics(matrix)}
        events[event] = {"test_chips": ids, "evaluation": evaluation,
                         "checkpoint_sha256": {"contextual": record["sha256"],
                                               "frozen": control["checkpoint_sha256"]}}
        print(f"Confirmed fixed precision policies for {event}", flush=True)
    reference_iou = metrics(totals["frozen_argmax"])["classes"][2]["iou"]
    pooled = {}
    for name, matrix in totals.items():
        measured = metrics(matrix)
        flood = measured["classes"][2]
        pooled[name] = {"confusion": matrix.tolist(), "metrics": measured,
                        "passes_gate": flood["precision"] is not None and flood["precision"] >= MIN_PRECISION
                        and flood["recall"] >= MIN_RECALL and flood["iou"] >= reference_iou}
    _write(output / "run.json", {"run_id": run_id, "events": events, "pooled": pooled,
                                "gate": {"min_precision": MIN_PRECISION, "min_recall": MIN_RECALL,
                                         "min_iou": "matched frozen argmax IoU"},
                                "study_sha256": _hash(study_path), "contextual_sha256": _hash(candidate_path),
                                "subset_sha256": _hash(args.subset), "source_sha256": _hash(Path(__file__)),
                                "inventory_sha256": _hash(output / "inventory.json")})
    print(f"Completed {run_id}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for option in ("raw-root", "output", "subset", "study", "contextual"):
        parser.add_argument("--" + option, type=Path, required=True)
    parser.add_argument("--threads", type=int, default=2)
    run(parser.parse_args())


if __name__ == "__main__":
    main()
