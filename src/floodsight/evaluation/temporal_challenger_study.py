"""Compare CPU radar-history challengers on the original paired reserve."""

import argparse
from collections import defaultdict
from datetime import datetime, timezone
import json
from pathlib import Path
from types import SimpleNamespace
from uuid import uuid4

import joblib
import numpy as np
from sklearn import __version__ as sklearn_version
from sklearn.ensemble import HistGradientBoostingClassifier

from floodsight.data.labels import IGNORE
from floodsight.evaluation.calibration import counts
from floodsight.evaluation.confirmation import _load
from floodsight.evaluation.contextual_study import PARAMETERS, _collect, _forecasts, _labels, _paired_data
from floodsight.evaluation.fallback import state_probabilities
from floodsight.evaluation.precision import predict
from floodsight.evaluation.segmentation import metrics
from floodsight.evaluation.study import _hash, _write
from floodsight.evaluation.temporal_challenger import choose_policy, fold_events, history_features, mean_event_iou


VARIANTS = {"expanded": "rtc_temporal", "relative": "rtc_challenger", "two_stage": "rtc_challenger"}


def _data(args):
    development, artifacts, hashes = {}, {}, {}
    for i, folder in enumerate(args.development):
        first, later, records, sources = _paired_data(SimpleNamespace(pairs=folder))
        for chip in [*first, *later] if i == 0 else later:
            chip_id = chip["chip_id"]
            if chip_id in development:
                raise ValueError(f"overlapping development input: {chip_id}")
            development[chip_id], artifacts[chip_id] = chip, records[chip_id]
        hashes[folder.name] = sources["pairs"]
    _, test, pairs, source = _paired_data(args)
    if set(development).intersection(chip["chip_id"] for chip in test):
        raise ValueError("reserve chip was included in development")
    return development.values(), test, artifacts | pairs, hashes | {args.pairs.name: source["pairs"]}


def _samples(raw_root, chips, artifacts, training, limit):
    events = defaultdict(list)
    for chip in sorted(chips, key=lambda row: row["chip_id"]):
        row = _collect(raw_root, chip, artifacts[chip["chip_id"]], training, limit,
                       temporal_extension=history_features)
        if training or any((patch.target != IGNORE).any() for patch in row.target):
            events[chip["event_id"]].append(row)
    return events


def _fit(groups, feature_name, two_stage):
    pooled = [(np.concatenate([row.train[feature_name] for row in rows]),
               np.concatenate([row.train_target for row in rows])) for rows in groups]
    features, target = (np.concatenate(group) for group in zip(*pooled, strict=True))
    if not np.array_equal(np.unique(target), [0, 1, 2]):
        raise ValueError("expected training data with all three classes")
    if not two_stage:
        return HistGradientBoostingClassifier(**PARAMETERS).fit(
            features, target, sample_weight=np.asarray([1., 2., 1.])[target])
    weights = np.concatenate([np.full(len(labels), 1. / len(labels)) for _, labels in pooled])
    weights /= weights.mean()
    wet = target > 0
    water = HistGradientBoostingClassifier(**PARAMETERS).fit(features, wet, sample_weight=weights)
    permanent = HistGradientBoostingClassifier(**PARAMETERS).fit(
        features[wet], target[wet] == 1, sample_weight=weights[wet])
    return water, permanent


def _forecast(model, feature_name, samples):
    if not isinstance(model, tuple):
        return _forecasts(model, feature_name, samples)
    features = np.concatenate([row.evaluation[feature_name] for row in samples])
    water, permanent = [estimator.predict_proba(features)[:, 1] for estimator in model]
    return state_probabilities(water, permanent)


def _result(matrix):
    return {"confusion": matrix.tolist(), "metrics": metrics(matrix)}


def run(args):
    prior = _load(args.baseline)
    development, test, artifacts, sources = _data(args)
    if sources[args.pairs.name] != prior["pairs_sha256"]:
        raise ValueError("baseline and candidate must use the same reserve")
    run_id = f"temporal-challenger-{datetime.now(timezone.utc):%Y%m%dT%H%M%SZ}-{uuid4().hex[:8]}"
    out = args.output / run_id
    out.mkdir(parents=True)
    train_events = _samples(args.raw_root, development, artifacts, True, args.sample_limit)
    test_events = _samples(args.raw_root, test, artifacts, False, args.sample_limit)
    if set(test_events) != set(prior["events"]):
        raise ValueError("baseline and candidate must score the same events")
    print(f"Cached {sum(map(len, train_events.values()))} development chips and "
          f"{sum(map(len, test_events.values()))} test chips", flush=True)
    results = {}
    for event, fresh in sorted(test_events.items()):
        train, validation = fold_events(train_events, event)
        target = _labels(fresh)
        control = prior["events"][event]
        frozen = np.asarray(control["evaluation"]["rtc_temporal"]["confusion"])
        ids = [row.chip["chip_id"] for row in fresh]
        if sorted(ids) != sorted(control["test_chips"]) or not np.array_equal(
                frozen.sum(axis=1), np.bincount(target[target != IGNORE], minlength=3)):
            raise ValueError(f"{event}: different chip or pixel support from the frozen model")

        fold = out / event
        fold.mkdir()
        inner = [_labels(train_events[key]) for key in validation]
        forecasts, inner_scores, checkpoints = {}, {}, {}
        for name, features in VARIANTS.items():
            model = _fit([train_events[key] for key in train], features, name == "two_stage")
            path = fold / f"{name}.joblib"
            joblib.dump(model, path, compress=3)
            checkpoints[name] = {"file": path.relative_to(out).as_posix(), "sha256": _hash(path)}
            inner_scores[name] = [_forecast(model, features, train_events[key]) for key in validation]
            forecasts[name] = _forecast(model, features, fresh)
        rule = choose_policy(inner_scores, inner)
        selected = forecasts[rule["model"]]
        rows = {name + "_argmax": counts(scores.argmax(axis=1), target) for name, scores in forecasts.items()}
        rows["selected"] = counts(predict(selected, selected[:, 2], rule["threshold"]), target)
        rows["frozen"] = frozen
        results[event] = {"training_chips": sorted(row.chip["chip_id"] for key in train for row in train_events[key]),
                          "validation_chips": sorted(row.chip["chip_id"] for key in validation
                                                     for row in train_events[key]),
                          "training_events": train, "validation_events": validation, "test_chips": ids,
                          "rule": rule, "checkpoints": checkpoints,
                          "evaluation": {name: _result(matrix) for name, matrix in rows.items()}}
        _write(out / f"{event}.json", results[event])
        print(json.dumps({"event": "temporal_challenger.fold.complete", "held_out": event}), flush=True)

    pooled = {}
    for name in rows:
        matrices = [np.asarray(record["evaluation"][name]["confusion"]) for record in results.values()]
        pooled[name] = {**_result(np.sum(matrices, axis=0)), "mean_event_iou": mean_event_iou(matrices)}
    frozen_iou = pooled["frozen"]["metrics"]["classes"][2]["iou"]
    for name, item in pooled.items():
        flood = item["metrics"]["classes"][2]
        item["passes_improvement_gate"] = (flood["iou"] > frozen_iou and (flood["precision"] or 0) >= .75
                                           and (flood["recall"] or 0) >= .65
                                           and item["mean_event_iou"] >= pooled["frozen"]["mean_event_iou"])
    _write(out / "run.json", {
        "run_id": run_id, "events": results, "pooled": pooled, "parameters": PARAMETERS,
        "sklearn": sklearn_version, "sample_limit": args.sample_limit, "pairs_sha256": sources,
        "baseline_sha256": _hash(args.baseline),
        "source_sha256": {p.name: _hash(p) for p in (Path(__file__), Path(__file__).with_name("temporal_challenger.py"),
                                                    Path(__file__).with_name("contextual_study.py"))},
    })
    print(json.dumps({"event": "temporal_challenger.complete", "run_id": run_id}), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("raw-root", "pairs", "baseline", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--development", type=Path, required=True, nargs="+")
    parser.add_argument("--sample-limit", type=int, default=2600)
    args = parser.parse_args()
    if args.sample_limit < 6:
        parser.error("sample limit must be at least six")
    run(args)


if __name__ == "__main__":
    main()
