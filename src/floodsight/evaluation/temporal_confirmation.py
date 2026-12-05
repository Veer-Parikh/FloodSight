"""Confirm frozen radar-history models on a later chip reserve without retraining."""

import argparse
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import torch

from floodsight.evaluation.calibration import counts
from floodsight.evaluation.confirmation import _load
from floodsight.evaluation.contextual_study import _collect, _forecasts, _labels, _paired_data
from floodsight.evaluation.precision_confirmation import _frozen_scores
from floodsight.evaluation.precision_study import MIN_PRECISION, MIN_RECALL
from floodsight.evaluation.segmentation import metrics
from floodsight.evaluation.study import _hash, _write


def run(args):
    prior_path = args.temporal / "run.json"
    prior = _load(prior_path)
    inv_path = args.temporal / "inventory.json"
    if _hash(inv_path) != prior["inventory_sha256"]:
        raise ValueError("prior radar-history inventory changed")
    reference_path = args.study / "run.json"
    reference = _load(reference_path)
    folds = {row["name"]: row for row in reference["protocols"]["event_holdout"]["folds"]}
    _, test, paired, sources = _paired_data(args)
    prior_samples = _load(inv_path)
    used = {row["chip_id"] for group in prior_samples.values() for row in group}
    groups = defaultdict(list)
    for chip in test:
        if chip["chip_id"] in used:
            raise ValueError("test chip has already been used in the radar-history study")
        groups[chip["event_id"]].append(chip)
    if not groups.keys() <= prior["events"].keys():
        raise ValueError("test set includes an event without a matching pretrained fold")
    results = {}
    totals = defaultdict(lambda: np.zeros((3, 3), dtype=np.int64))
    torch.set_num_threads(2)
    for event, chips in sorted(groups.items()):
        fold = prior["events"][event]
        if event in fold["training_events"] or event in fold["validation_events"]:
            raise ValueError("test event has leaked into fitting")
        rows = [_collect(args.raw_root, chip, paired[chip["chip_id"]], False, 0) for chip in chips]
        target = _labels(rows)
        ids = [chip["chip_id"] for chip in chips]
        frozen = folds[event]["variants"]["fused"]
        reference_scores = _frozen_scores(args.raw_root, {"chips": chips}, ids, args.study,
                                          frozen, reference["config"], rows)
        decisions = {"frozen": reference_scores.argmax(axis=1)}
        digests = {"frozen": frozen["checkpoint_sha256"]}
        for name in ("rtc_static", "rtc_temporal"):
            model = fold["models"][name]
            path = args.temporal / event / model["checkpoint"]
            if _hash(path) != model["sha256"]:
                raise ValueError(f"checkpoint changed: {name}")
            decisions[name] = _forecasts(joblib.load(path), name, rows).argmax(axis=1)
            digests[name] = model["sha256"]
        evaluation = {}
        for name, predicted in decisions.items():
            matrix = counts(predicted, target)
            totals[name] += matrix
            evaluation[name] = {"confusion": matrix.tolist(), "metrics": metrics(matrix)}
        results[event] = {"test_chips": ids, "checkpoint_sha256": digests, "evaluation": evaluation,
                          "cross_platform_chips": [chip for chip in ids
                                                   if paired[chip][1]["history_platform"] != paired[chip][1]["platform"]]}
        print(f"Confirmed unchanged temporal models for {event}", flush=True)
    reference_iou = metrics(totals["frozen"])["classes"][2]["iou"]
    evaluated = {}
    for name, matrix in totals.items():
        report = metrics(matrix)
        flood = report["classes"][2]
        evaluated[name] = {"confusion": matrix.tolist(), "metrics": report,
                           "passes_gate": flood["precision"] is not None and flood["precision"] >= MIN_PRECISION
                           and flood["recall"] >= MIN_RECALL and flood["iou"] >= reference_iou}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    _write(args.output, {"utc": datetime.now(timezone.utc).isoformat(), "events": results, "pooled": evaluated,
                         "radar_study_sha256": _hash(prior_path), "frozen_study_sha256": _hash(reference_path),
                         "pairs_sha256": sources["pairs"], "source_sha256": _hash(Path(__file__))})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("raw-root", "pairs", "temporal", "study", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    run(parser.parse_args())


if __name__ == "__main__":
    main()
