"""Evaluate fixed rules for combining frozen radar-history and single-date models."""

import argparse
from collections import defaultdict
from datetime import datetime, timezone
import json
from pathlib import Path

import numpy as np

from floodsight.evaluation.calibration import counts
from floodsight.evaluation.confirmation import _load
from floodsight.evaluation.precision import predict
from floodsight.evaluation.segmentation import metrics
from floodsight.evaluation.study import _hash, _write
from floodsight.evaluation.temporal_challenger import mean_event_iou


def fusion_predictions(temporal, single_date, threshold):
    """Compute fixed votes and a flood-recovery rule without fitting on the test event."""
    frozen = temporal.argmax(axis=1)
    recovery = (temporal[:, 2] >= .20) & (single_date[:, 2] >= max(.65, threshold or 0))
    return {"frozen": frozen, "single_date": predict(single_date, single_date[:, 2], threshold),
            "equal_mean": ((temporal + single_date) / 2).argmax(axis=1),
            "recovery": np.where(recovery, 2, frozen)}


def _verify_fold(fold, event):
    if event in fold["training_events"] or event in fold["validation_events"]:
        raise ValueError(f"{event}: cannot evaluate a model trained or selected using this event")


def _load_model(root, path, digest):
    import joblib

    model_path = root / path
    if _hash(model_path) != digest:
        raise ValueError(f"checkpoint changed: {model_path}")
    return joblib.load(model_path)


def run(args):
    from floodsight.evaluation.contextual_study import _collect, _forecasts, _labels, _paired_data
    from floodsight.evaluation.fallback import relative_features
    from floodsight.evaluation.fallback_study import _forecast as forecast_fallback

    prior = _load(args.baseline)
    temporal_run = _load(args.temporal / "run.json")
    static_run = _load(args.single_date / "run.json")
    _, test, paired, sources = _paired_data(args)
    if (sources["pairs"] != prior["pairs_sha256"]
            or _hash(args.temporal / "run.json") != prior["radar_study_sha256"]):
        raise ValueError("reserve or radar-history run differs from the frozen comparison")
    groups = defaultdict(list)
    for chip in test:
        groups[chip["event_id"]].append(chip)
    if set(groups) != set(prior["events"]):
        raise ValueError("reserve has changed event membership")
    results = {}
    for event, chips in sorted(groups.items()):
        temporal_fold = temporal_run["events"][event]
        static_fold = static_run["events"][event]
        for fold in (temporal_fold, static_fold):
            _verify_fold(fold, event)
        ids = [chip["chip_id"] for chip in chips]
        if sorted(ids) != sorted(prior["events"][event]["test_chips"]) or not set(ids) <= set(static_fold["test_chips"]):
            raise ValueError(f"{event}: scored chips differ from the frozen benchmark")
        temporal_ref = temporal_fold["models"]["rtc_temporal"]
        temporal = _load_model(args.temporal / event, temporal_ref["checkpoint"], temporal_ref["sha256"])
        single = _load_model(args.single_date, static_fold["checkpoint"], static_fold["sha256"])
        paired_rows = [_collect(args.raw_root, chip, paired[chip["chip_id"]], False, 0) for chip in chips]
        static_rows = [_collect(args.raw_root, chip, None, False, 0, single_date_features=relative_features)
                       for chip in chips]
        if any((a.chip_id, a.row, a.col) != (b.chip_id, b.row, b.col)
               for pair in zip(paired_rows, static_rows, strict=True)
               for a, b in zip(pair[0].target, pair[1].target, strict=True)):
            raise ValueError("temporal and static window grids do not agree")
        target = _labels(paired_rows)
        scores = _forecasts(temporal, "rtc_temporal", paired_rows)
        static_scores = forecast_fallback(single, static_rows)
        predictions = fusion_predictions(scores, static_scores, static_fold["rule"]["threshold"])
        matrices = {name: counts(predicted, target) for name, predicted in predictions.items()}
        if matrices["frozen"].tolist() != prior["events"][event]["evaluation"]["rtc_temporal"]["confusion"]:
            raise ValueError(f"{event}: frozen predictions differ from prior evaluation")
        results[event] = {"test_chips": ids, "checkpoints": {"temporal": temporal_ref["sha256"],
                                                             "single_date": static_fold["sha256"]},
                          "evaluation": {name: {"confusion": m.tolist(), "metrics": metrics(m)}
                                         for name, m in matrices.items()}}
        print(json.dumps({"event": "temporal_fusion.fold.complete", "held_out": event}), flush=True)
    pooled = {}
    for name in predictions:
        matrices = [np.asarray(row["evaluation"][name]["confusion"]) for row in results.values()]
        merged = np.sum(matrices, axis=0)
        pooled[name] = {"confusion": merged.tolist(), "metrics": metrics(merged),
                        "mean_event_iou": mean_event_iou(matrices)}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    _write(args.output, {"utc": datetime.now(timezone.utc).isoformat(), "events": results, "pooled": pooled,
                         "data_sha256": sources["pairs"], "baseline_sha256": _hash(args.baseline),
                         "temporal_run_sha256": _hash(args.temporal / "run.json"),
                         "single_date_run_sha256": _hash(args.single_date / "run.json"),
                         "source_sha256": _hash(Path(__file__)),
                         "recovery_thresholds": {"history_probability": .20, "single_date_floor": .65}})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("raw-root", "pairs", "baseline", "temporal", "single-date", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    run(parser.parse_args())


if __name__ == "__main__":
    main()
