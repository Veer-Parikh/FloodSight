"""Calibrate the frozen fusion model on events withheld by both components."""

import argparse
from collections import defaultdict
from datetime import datetime, timezone
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from floodsight.evaluation.calibration import counts
from floodsight.evaluation.confirmation import _load
from floodsight.evaluation.segmentation import metrics
from floodsight.evaluation.study import _hash, _write
from floodsight.evaluation.temporal_challenger import mean_event_iou
from floodsight.evaluation.temporal_fusion import _load_model, _verify_fold


OFFSETS = (0., -.05, .05, -.10, .10, -.15, .15)


def shared_validation(temporal, static, outer):
    candidates = set(temporal["validation_events"]) & set(static["validation_events"])
    return sorted(candidates - set(temporal["training_events"]) - set(static["training_events"]) - {outer})


def _classify(probabilities, bias):
    return (probabilities + [0., 0., bias]).argmax(axis=1)


def select_bias(probabilities, target):
    reference = metrics(counts(_classify(probabilities, 0), target))["classes"][2]
    best = {"bias": 0., "validation": reference, "argmax_validation": reference}
    if not reference["support"]:
        return best
    for bias in OFFSETS[1:]:
        candidate = metrics(counts(_classify(probabilities, bias), target))["classes"][2]
        if ((candidate["precision"] or 0) >= .75 and (candidate["recall"] or 0) >= .65
                and candidate["iou"] >= reference["iou"] + .01
                and candidate["iou"] > best["validation"]["iou"]):
            best.update(bias=bias, validation=candidate)
    return best


def _scores(args, chips, pairs, temporal, static):
    from floodsight.evaluation.contextual_study import _collect, _forecasts, _labels
    from floodsight.evaluation.fallback import relative_features
    from floodsight.evaluation.fallback_study import _forecast

    paired = [_collect(args.raw_root, chip, pairs[chip["chip_id"]], False, 0) for chip in chips]
    single = [_collect(args.raw_root, chip, None, False, 0, single_date_features=relative_features)
              for chip in chips]
    return (_forecasts(temporal, "rtc_temporal", paired) + _forecast(static, single)) / 2, _labels(paired)


def run(args):
    from floodsight.evaluation.contextual_study import _paired_data

    prior = _load(args.fusion)
    radar_path, static_path = args.temporal / "run.json", args.single_date / "run.json"
    radar_run, static_run = _load(radar_path), _load(static_path)
    _, outer_chips, outer_pairs, source = _paired_data(args)
    inner_a, inner_b, inner_pairs, calibration_source = _paired_data(SimpleNamespace(pairs=args.calibration))
    if (prior["data_sha256"] != source["pairs"] or prior["temporal_run_sha256"] != _hash(radar_path)
            or prior["single_date_run_sha256"] != _hash(static_path)
            or radar_run["inputs_sha256"]["pairs"] != calibration_source["pairs"]):
        raise ValueError("checkpoints or inputs differ from the fixed-fusion comparison")
    if {row["chip_id"] for row in outer_chips} & {row["chip_id"] for row in inner_a + inner_b}:
        raise ValueError("calibration and reserve chip IDs overlap")
    reserve, calibration = defaultdict(list), defaultdict(list)
    for row in outer_chips:
        reserve[row["event_id"]].append(row)
    for row in inner_a + inner_b:
        calibration[row["event_id"]].append(row)
    if set(reserve) != set(prior["events"]):
        raise ValueError("incorrect outer event membership")

    results = {}
    for event, test in sorted(reserve.items()):
        radar_fold, static_fold = radar_run["events"][event], static_run["events"][event]
        for fold in (radar_fold, static_fold):
            _verify_fold(fold, event)
        validation_events = shared_validation(radar_fold, static_fold, event)
        inner = [chip for name in validation_events for chip in calibration[name]]
        radar_ref = radar_fold["models"]["rtc_temporal"]
        radar = _load_model(args.temporal / event, radar_ref["checkpoint"], radar_ref["sha256"])
        static = _load_model(args.single_date, static_fold["checkpoint"], static_fold["sha256"])
        if inner:
            scores, target = _scores(args, inner, inner_pairs, radar, static)
            rule = select_bias(scores, target)
        else:
            rule = {"bias": 0., "validation": None, "argmax_validation": None}
        test_ids = [chip["chip_id"] for chip in test]
        if sorted(test_ids) != sorted(prior["events"][event]["test_chips"]):
            raise ValueError(f"{event}: reserve chip membership differs")
        test_scores, test_target = _scores(args, test, outer_pairs, radar, static)
        equal = counts(_classify(test_scores, 0.), test_target)
        if equal.tolist() != prior["events"][event]["evaluation"]["equal_mean"]["confusion"]:
            raise ValueError(f"{event}: reconstructed equal-mean prediction changed")
        tuned = counts(_classify(test_scores, rule["bias"]), test_target)
        results[event] = {"validation_events": validation_events, "validation_chips": [c["chip_id"] for c in inner],
                          "test_chips": test_ids, "rule": rule, "evaluation": {
                              name: {"confusion": matrix.tolist(), "metrics": metrics(matrix)}
                              for name, matrix in (("equal_mean", equal), ("calibrated", tuned))}}
        print(json.dumps({"event": "fusion_calibration.fold.complete", "held_out": event,
                          "validation_events": validation_events, "bias": rule["bias"]}), flush=True)
    pooled = {}
    for name in ("equal_mean", "calibrated"):
        rows = [np.asarray(fold["evaluation"][name]["confusion"]) for fold in results.values()]
        merged = np.sum(rows, axis=0)
        pooled[name] = {"confusion": merged.tolist(), "metrics": metrics(merged),
                        "mean_event_iou": mean_event_iou(rows)}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    _write(args.output, {"utc": datetime.now(timezone.utc).isoformat(), "events": results, "pooled": pooled,
                         "retrospective": True, "offsets": OFFSETS, "calibration_pairs_sha256": calibration_source["pairs"],
                         "fusion_sha256": _hash(args.fusion), "source_sha256": _hash(Path(__file__))})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("raw-root", "pairs", "calibration", "fusion", "temporal", "single-date", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    run(parser.parse_args())


if __name__ == "__main__":
    main()
