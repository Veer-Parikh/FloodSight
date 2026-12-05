"""Test a two-stage single-date classifier on the existing independent chip reserve."""

import argparse
from collections import defaultdict
from datetime import datetime, timezone
import json
from pathlib import Path
from uuid import uuid4

import joblib
import numpy as np
from sklearn import __version__ as sklearn_version
from sklearn.ensemble import HistGradientBoostingClassifier

from floodsight.data.labels import IGNORE
from floodsight.evaluation.calibration import counts
from floodsight.evaluation.confirmation import _load
from floodsight.evaluation.contextual_study import PARAMETERS, _collect, _labels, _regular_data
from floodsight.evaluation.fallback import relative_features, state_probabilities
from floodsight.evaluation.precision import fit_operating_point, predict
from floodsight.evaluation.precision_study import MIN_PRECISION, MIN_RECALL
from floodsight.evaluation.segmentation import metrics
from floodsight.evaluation.study import _hash, _write


def _fit(samples):
    features = np.concatenate([row.train["contextual"] for row in samples])
    target = np.concatenate([row.train_target for row in samples])
    if set(target.tolist()) != {0, 1, 2}:
        raise ValueError("development events must contain all three label classes")
    wet = target > 0
    water = HistGradientBoostingClassifier(**PARAMETERS).fit(features, wet)
    permanent = HistGradientBoostingClassifier(**PARAMETERS).fit(features[wet], target[wet] == 1)
    return (water, permanent), np.bincount(target, minlength=3).tolist()


def _forecast(models, samples):
    features = np.concatenate([row.evaluation["contextual"] for row in samples])
    water, permanent = [model.predict_proba(features)[:, 1] for model in models]
    return state_probabilities(water, permanent)


def _summarize(matrix):
    return {"confusion": matrix.tolist(), "metrics": metrics(matrix)}


def run(args):
    baseline = _load(args.baseline)
    if baseline["subset_sha256"] != _hash(args.test):
        raise ValueError("baseline and candidate reserve differ")
    output = args.output / f"fallback-{datetime.now(timezone.utc):%Y%m%dT%H%M%SZ}-{uuid4().hex[:8]}"
    output.mkdir(parents=True)
    args.output = output
    development, test, _, sources = _regular_data(args)
    _write(output / "inventory.json", {"development": development, "test": test})
    grouped = []
    for chips, training in ((development, True), (test, False)):
        by_event = defaultdict(list)
        for chip in chips:
            sample = _collect(args.raw_root, chip, None, training, args.sample_limit,
                              single_date_features=relative_features)
            if any((patch.target != IGNORE).any() for patch in sample.target):
                by_event[chip["event_id"]].append(sample)
        grouped.append(by_event)
    development_events, test_events = grouped
    order = sorted(development_events)
    if set(test_events) != set(baseline["events"]) or set(test_events) - set(order):
        raise ValueError("held-out event membership differs from the baseline or development pool")
    events = {}
    totals = defaultdict(lambda: np.zeros((3, 3), dtype=np.int64))
    for event, fresh in sorted(test_events.items()):
        index = order.index(event)
        eligible = order[index + 1:] + order[:index]
        inner, training = eligible[:2], eligible[2:]
        train = [row for key in training for row in development_events[key]]
        validation = [row for key in inner for row in development_events[key]]
        target, validation_target = _labels(fresh), _labels(validation)

        control = baseline["events"][event]
        ids = sorted(row.chip["chip_id"] for row in fresh)
        frozen = np.asarray(control["evaluation"]["frozen_argmax"]["confusion"])
        if ids != sorted(control["test_chips"]) or not np.array_equal(
                frozen.sum(axis=1), np.bincount(target[target != IGNORE], minlength=3)):
            raise ValueError(f"{event}: baseline and candidate have different chip or pixel coverage")

        models, support = _fit(train)
        path = output / f"{event}.joblib"
        joblib.dump(models, path, compress=3)
        validation_scores = _forecast(models, validation)
        rule = fit_operating_point({"reference": validation_scores[:, 2]}, validation_target,
                                   MIN_PRECISION, MIN_RECALL)
        predictions = _forecast(models, fresh)
        matrices = {
            "frozen": frozen,
            "two_stage_argmax": counts(predictions.argmax(axis=1), target),
            "two_stage_precision": counts(predict(predictions, predictions[:, 2], rule["threshold"]), target),
        }
        for name, matrix in matrices.items():
            totals[name] += matrix
        events[event] = {
            "training_events": training, "validation_events": inner, "test_chips": ids,
            "training_support": support, "rule": rule, "checkpoint": path.name, "sha256": _hash(path),
            "evaluation": {name: _summarize(matrix) for name, matrix in matrices.items()},
        }
        _write(output / f"{event}.json", events[event])
        print(json.dumps({"event": "fallback.fold.complete", "flood_event": event}), flush=True)

    reference_iou = metrics(totals["frozen"])["classes"][2]["iou"]
    pooled = {}
    for name, matrix in totals.items():
        summary = _summarize(matrix)
        row = summary["metrics"]["classes"][2]
        summary["passes_gate"] = (row["precision"] is not None and row["precision"] >= MIN_PRECISION
                                  and row["recall"] >= MIN_RECALL and row["iou"] >= reference_iou)
        pooled[name] = summary
    _write(output / "run.json", {
        "run_id": output.name, "events": events, "pooled": pooled, "sample_limit": args.sample_limit,
        "parameters": PARAMETERS, "sklearn": sklearn_version, "inputs_sha256": sources,
        "inventory_sha256": _hash(output / "inventory.json"), "baseline_sha256": _hash(args.baseline),
        "source_sha256": {path.name: _hash(path) for path in (Path(__file__), Path(__file__).with_name("fallback.py"))},
    })
    print(json.dumps({"event": "fallback.complete", "run_id": output.name}), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("raw-root", "test", "baseline", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--development", type=Path, nargs="+", required=True)
    parser.add_argument("--sample-limit", type=int, default=1400)
    args = parser.parse_args()
    if args.sample_limit < 6:
        parser.error("sample limit must be at least six")
    run(args)


if __name__ == "__main__":
    main()
