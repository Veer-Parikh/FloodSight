"""Score frozen CPU flood models on the original windows and their spatial complement."""

import argparse
from collections import defaultdict
from datetime import datetime, timezone
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from floodsight.data.labels import IGNORE, derive
from floodsight.evaluation.area import Coverage, Grid
from floodsight.evaluation.calibration import counts
from floodsight.evaluation.confirmation import _load
from floodsight.evaluation.contextual import contextual_features
from floodsight.evaluation.contextual_study import (
    OPTICAL, ORIGINS, RADAR, WINDOW, _forecasts, _paired_data, _temporal_raster,
)
from floodsight.evaluation.fallback import relative_features
from floodsight.evaluation.fallback_study import _forecast as forecast_single_date
from floodsight.evaluation.precision import predict
from floodsight.evaluation.segmentation import metrics
from floodsight.evaluation.study import _hash, _write
from floodsight.evaluation.temporal_challenger import history_features, mean_event_iou
from floodsight.evaluation.temporal_challenger_study import VARIANTS, _forecast
from floodsight.evaluation.temporal_fusion import _load_model, _verify_fold
from floodsight.training.dataset import _read


def spatial_footprints(chips, in_window):
    """Deduplicate within an event, prioritizing all previously scored windows."""
    coverage = Coverage()
    windows = [coverage.claim(grid, (target != IGNORE) & in_window) for grid, target in chips]
    remaining = [coverage.claim(grid, (target != IGNORE) & ~in_window) for grid, target in chips]
    return windows, remaining


def spatial_predictions(history, static, selected, threshold):
    average = (history + static) / 2
    return {
        "frozen": history.argmax(axis=1),
        "equal_mean": average.argmax(axis=1),
        "selected": predict(selected, selected[:, 2], threshold),
        "challenger_mean": ((average + selected) / 2).argmax(axis=1),
    }


def _read_inputs(raw, chip, pair):
    products = chip["products"]
    radar = _read(raw, products["radar"], RADAR).astype(np.float32).filled(np.nan)
    optical = _read(raw, products["optical"], OPTICAL).astype(np.float32).filled(np.nan)
    paired = _temporal_raster(pair[0], chip, pair[1])
    hand = _read(raw, products["water"], ["water"])[0]
    permanent = _read(raw, products["permanent"], ["permanent"])[0]
    target = derive(hand, permanent)
    valid = np.isfinite(radar).all(axis=0) & np.isfinite(optical).all(axis=0)
    target[~(valid & np.isfinite(paired).all(axis=0))] = IGNORE
    return radar, optical, paired, target


def _score_chip(inputs, included, models, rule):
    radar, optical, paired, _ = inputs
    temporal, single_date, challenger = models
    temporal_features = contextual_features(paired[:2], optical, paired[2:6])[included]
    static_features = relative_features(radar, optical)[included]
    selected_features = temporal_features
    if rule["model"] != "expanded":
        selected_features = history_features(paired[:2], optical, paired[2:6])[included]

    features = SimpleNamespace(evaluation={
        "rtc_temporal": temporal_features,
        "contextual": static_features,
        VARIANTS[rule["model"]]: selected_features,
    })
    return spatial_predictions(
        _forecasts(temporal, "rtc_temporal", [features]),
        forecast_single_date(single_date, [features]),
        _forecast(challenger, VARIANTS[rule["model"]], [features]),
        rule["threshold"],
    )


def _result(matrix):
    return {"confusion": matrix.tolist(), "metrics": metrics(matrix)}


def run(args):
    fusion = _load(args.fusion)
    history_run_path = args.temporal / "run.json"
    static_run_path = args.single_date / "run.json"
    challenger_run_path = args.challenger / "run.json"
    history, static, challenger = map(_load, (history_run_path, static_run_path, challenger_run_path))
    _, test, paired, sources = _paired_data(args)
    if (
        sources["pairs"] != fusion["data_sha256"]
        or sources["pairs"] != challenger["pairs_sha256"][args.pairs.name]
        or _hash(history_run_path) != fusion["temporal_run_sha256"]
        or _hash(static_run_path) != fusion["single_date_run_sha256"]
        or challenger["baseline_sha256"] != fusion["baseline_sha256"]
    ):
        raise ValueError("reserve or checkpoints differ from the matched comparison")

    groups = defaultdict(list)
    for chip in sorted(test, key=lambda row: row["chip_id"]):
        groups[chip["event_id"]].append(chip)
    if groups.keys() != fusion["events"].keys() or groups.keys() != challenger["events"].keys():
        raise ValueError("reserve has changed event membership")

    results = {}
    for event, chips in sorted(groups.items()):
        prior, history_fold, static_fold, extra = (
            run["events"][event] for run in (fusion, history, static, challenger)
        )
        for fold in (history_fold, static_fold, extra):
            _verify_fold(fold, event)
        ids = [chip["chip_id"] for chip in chips]
        if ids != sorted(prior["test_chips"]) or ids != sorted(extra["test_chips"]):
            raise ValueError(f"{event}: reserve has changed chip membership")
        if set(ids).intersection(extra["training_chips"] + extra["validation_chips"]):
            raise ValueError(f"{event}: candidate was fitted or selected using reserve chips")

        first = history_fold["models"]["rtc_temporal"]
        third = extra["checkpoints"][extra["rule"]["model"]]
        models = (
            _load_model(args.temporal / event, first["checkpoint"], first["sha256"]),
            _load_model(args.single_date, static_fold["checkpoint"], static_fold["sha256"]),
            _load_model(args.challenger, third["file"], third["sha256"]),
        )
        rasters = [_read_inputs(args.raw_root, chip, paired[chip["chip_id"]]) for chip in chips]
        grids = [Grid(**chip["grid"]) for chip in chips]
        in_window = np.zeros(grids[0].shape, dtype=bool)
        for row in ORIGINS:
            for col in ORIGINS:
                in_window[row:row + WINDOW, col:col + WINDOW] = True
        windows, remaining = spatial_footprints(
            [(grid, pixels[3]) for grid, pixels in zip(grids, rasters, strict=True)], in_window
        )
        matrices = {name: defaultdict(lambda: np.zeros((3, 3), dtype=np.int64))
                    for name in ("windows", "remaining")}
        for pixels, old, new in zip(rasters, windows, remaining, strict=True):
            included = old | new
            if not included.any():
                continue
            in_old = old[included]
            target = pixels[3][included]
            predictions = _score_chip(pixels, included, models, extra["rule"])
            for model, predicted in predictions.items():
                matrices["windows"][model] += counts(predicted[in_old], target[in_old])
                matrices["remaining"][model] += counts(predicted[~in_old], target[~in_old])
        references = {"frozen": prior, "equal_mean": prior, "selected": extra}
        for model, previous in references.items():
            if matrices["windows"][model].tolist() != previous["evaluation"][model]["confusion"]:
                raise ValueError(f"{event}: published window confusion differs for {model}")
        results[event] = {
            "test_chips": ids,
            "challenger_rule": extra["rule"],
            "checkpoints": {"frozen": first["sha256"], "single_date": static_fold["sha256"],
                            "challenger": third["sha256"]},
            **{name: {model: _result(matrix) for model, matrix in values.items()}
               for name, values in matrices.items()},
        }
        print(json.dumps({"event": "temporal_spatial.fold.complete", "held_out": event,
                          "remaining_pixels": int(matrices["remaining"]["frozen"].sum())}), flush=True)

    pooled = {}
    for name in matrices:
        pooled[name] = {}
        for model in matrices[name]:
            per_event = [np.asarray(row[name][model]["confusion"]) for row in results.values()]
            pooled[name][model] = {
                **_result(np.sum(per_event, axis=0)),
                "mean_event_iou": mean_event_iou(per_event),
            }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    _write(args.output, {
        "utc": datetime.now(timezone.utc).isoformat(),
        "events": results,
        "pooled": pooled,
        "pairs_sha256": sources["pairs"],
        "fusion_sha256": _hash(args.fusion),
        "history_run_sha256": _hash(history_run_path),
        "single_date_run_sha256": _hash(static_run_path),
        "challenger_run_sha256": _hash(challenger_run_path),
        "source_sha256": _hash(Path(__file__)),
        "challenger_mean_weights": {"frozen": .25, "single_date": .25, "challenger": .5},
        "window_origins": ORIGINS,
        "window_size": WINDOW,
    })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("raw-root", "pairs", "fusion", "temporal", "single-date", "challenger", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    run(parser.parse_args())


if __name__ == "__main__":
    main()
