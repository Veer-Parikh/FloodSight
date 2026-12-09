"""Train and compare CPU spatial-feature models with event-disjoint outer folds."""

import argparse
from collections import defaultdict
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

import joblib
import numpy as np
import rasterio
from sklearn import __version__ as sklearn_version
from sklearn.ensemble import HistGradientBoostingClassifier

from floodsight.data.inventory import _same_grid, inventory
from floodsight.data.labels import IGNORE, derive
from floodsight.data.temporal_pair import BANDS
from floodsight.evaluation.calibration import counts
from floodsight.evaluation.calibration_study import _valid_area
from floodsight.evaluation.confirmation import _load
from floodsight.evaluation.contextual import contextual_features, sample_indices
from floodsight.evaluation.precision import fit_operating_point, predict
from floodsight.evaluation.precision_study import MIN_PRECISION, MIN_RECALL
from floodsight.evaluation.segmentation import metrics
from floodsight.evaluation.study import _hash, _write
from floodsight.training.dataset import Patch, _read


RADAR = ["VV", "VH"]
OPTICAL = ["B4", "B3", "B2", "B8", "B11", "B12"]
ORIGINS = (64, 192, 384)
WINDOW = 64
SEED = 71
PARAMETERS = {"max_iter": 120, "max_leaf_nodes": 31, "learning_rate": .09,
              "min_samples_leaf": 25, "l2_regularization": 1., "early_stopping": False,
              "random_state": SEED}


@dataclass
class ChipSamples:
    chip: dict
    train: dict
    evaluation: dict
    target: list
    train_target: np.ndarray


def _temporal_raster(root, chip, record):
    path = root / record["artifact"]
    if _hash(path) != record["sha256"]:
        raise ValueError(f"changed temporal artifact for {chip['chip_id']}")
    with rasterio.open(path) as raster:
        grid = {"crs": raster.crs.to_string(), "transform": list(raster.transform)[:6],
                "width": raster.width, "height": raster.height}
        if not _same_grid(chip["grid"], grid) or raster.descriptions != BANDS:
            raise ValueError(f"invalid temporal raster layout for {chip['chip_id']}")
        return raster.read()


def _collect(raw, chip, temporal, training, sample_limit,
             single_date_features=contextual_features, temporal_extension=None):
    products = chip["products"]
    optical = _read(raw, products["optical"], OPTICAL).astype(np.float32).filled(np.nan)
    original = _read(raw, products["radar"], RADAR).astype(np.float32).filled(np.nan)
    hand = _read(raw, products["water"], ["water"])[0]
    permanent = _read(raw, products["permanent"], ["permanent"])[0]
    target = derive(hand, permanent)
    target[~np.isfinite(optical).all(axis=0) | ~np.isfinite(original).all(axis=0)] = IGNORE
    if temporal is None:
        features = {"contextual": single_date_features(original, optical)}
    else:
        paired = _temporal_raster(temporal[0], chip, temporal[1])
        target[~np.isfinite(paired).all(axis=0)] = IGNORE
        features = {"rtc_static": contextual_features(paired[:2], optical),
                    "rtc_temporal": contextual_features(paired[:2], optical, paired[2:6])}
    if temporal is not None and temporal_extension is not None:
        features['rtc_challenger'] = temporal_extension(paired[:2], optical, paired[2:6])
    chip_id = chip["chip_id"]
    rng = np.random.default_rng([SEED, int(chip_id.rsplit("_", 1)[1])])
    train = sample_indices(target.ravel(), rng, sample_limit) if training else np.array([], dtype=int)
    windows = [(row, col, np.s_[row:row + WINDOW, col:col + WINDOW])
               for row in ORIGINS for col in ORIGINS]
    return ChipSamples(chip, {key: values.reshape(-1, values.shape[-1])[train]
                              for key, values in features.items()},
                       {key: np.concatenate([values[region].reshape(-1, values.shape[-1])
                                             for _, _, region in windows])
                        for key, values in features.items()},
                       [Patch(chip_id, row, col, None, target[region]) for row, col, region in windows],
                       target.ravel()[train])


def _labels(rows):
    return _valid_area([patch for row in rows for patch in row.target],
                       {"chips": [row.chip for row in rows]})[0]


def _forecasts(model, name, rows):
    features = np.concatenate([row.evaluation[name] for row in rows])
    result = np.zeros((len(features), 3), dtype=np.float32)
    result[:, model.classes_] = model.predict_proba(features)
    return result


def _fit(output, name, train, validation, fresh, validation_target, test_target):
    features = np.concatenate([row.train[name] for row in train])
    target = np.concatenate([row.train_target for row in train])
    if len(np.unique(target)) < 2:
        raise ValueError("training data needs at least two classes")
    model = HistGradientBoostingClassifier(**PARAMETERS)
    model.fit(features, target, sample_weight=np.asarray([1., 2., 1.])[target])
    checkpoint = output / f"{name}.joblib"
    joblib.dump(model, checkpoint, compress=3)
    inner = _forecasts(model, name, validation)
    rule = fit_operating_point({"reference": inner[:, 2]}, validation_target, MIN_PRECISION, MIN_RECALL)
    scores = _forecasts(model, name, fresh)
    decisions = {"argmax": scores.argmax(axis=1), "precision": predict(scores, scores[:, 2], rule["threshold"])}
    matrices = {name + "_" + mode: counts(values, test_target) for mode, values in decisions.items()}
    return {"selection": rule, "training_class_pixels": np.bincount(target, minlength=3).tolist(),
            "sha256": _hash(checkpoint), "checkpoint": checkpoint.name}, matrices


def _regular_data(args):
    checked = inventory(args.raw_root, _load(args.test))
    _write(args.output / "test-inventory.json", checked)
    incoming, development = checked["chips"], []
    seen = {row["chip_id"] for row in incoming}
    for path in args.development:
        for row in inventory(args.raw_root, _load(path))["chips"]:
            if row["chip_id"] in seen:
                raise ValueError("duplicate chip in development/test sources")
            seen.add(row["chip_id"])
            development.append(row)
    return development, incoming, {}, {path.name: _hash(path) for path in [*args.development, args.test]}


def _paired_data(args):
    pair_manifest = args.pairs / "pairs.json"
    sources = _load(pair_manifest)
    inventory_path = args.pairs / "inventory.json"
    if _hash(inventory_path) != sources["inventory_sha256"]:
        raise ValueError("temporal inventory has changed")
    chips = {row["chip_id"]: row for row in _load(inventory_path)["chips"]}
    partition = defaultdict(list)
    paired = {}
    for chip_id, row in sources["chips"].items():
        if "artifact" not in row:
            continue
        chip = chips[chip_id]
        if chip["event_id"] != row["event"]:
            raise ValueError("temporal artifact has different event membership")
        partition[row["partition"]].append(chip)
        paired[chip_id] = (args.pairs, row)
    return partition["development"], partition["test"], paired, {"pairs": _hash(pair_manifest)}


def run(args):
    run_id = f"contextual-{datetime.now(timezone.utc):%Y%m%dT%H%M%SZ}-{uuid4().hex[:8]}"
    args.output = args.output / run_id
    args.output.mkdir(parents=True)
    development, incoming, paired, sources = _paired_data(args) if args.pairs else _regular_data(args)
    train_events, test_events = defaultdict(list), defaultdict(list)
    for rows, group, training in ((development, train_events, True), (incoming, test_events, False)):
        for chip in rows:
            samples = _collect(args.raw_root, chip, paired.get(chip["chip_id"]), training, args.sample_limit)
            if any((patch.target != IGNORE).any() for patch in samples.target):
                group[chip["event_id"]].append(samples)
        print(f"Prepared {len(rows)} {'development' if training else 'test'} chips", flush=True)
    events = sorted(train_events.keys() & test_events.keys())
    if len(events) < 3:
        raise ValueError("comparison needs at least three events with paired development and test chips")
    _write(args.output / "inventory.json", {"development": development, "test": incoming})
    results, totals = {}, {}
    for i, held in enumerate(events):
        remaining = events[i + 1:] + events[:i]
        calibration = remaining[:(1 if args.pairs else 2)]
        training = remaining[len(calibration):]
        train = [row for event in training for row in train_events[event]]
        validation = [row for event in calibration for row in train_events[event]]
        fresh = test_events[held]
        validation_target, test_target = _labels(validation), _labels(fresh)
        fold = args.output / held
        fold.mkdir()
        models, evaluated = {}, {}
        for name in train[0].train:
            models[name], matrices = _fit(fold, name, train, validation, fresh, validation_target, test_target)
            for decision, matrix in matrices.items():
                totals[decision] = totals.get(decision, np.zeros((3, 3), dtype=np.int64)) + matrix
                evaluated[decision] = {"confusion": matrix.tolist(), "metrics": metrics(matrix)}
        results[held] = {"training_events": training, "validation_events": calibration,
                         "test_chips": [row.chip["chip_id"] for row in fresh],
                         "models": models, "evaluation": evaluated}
        _write(fold / "result.json", results[held])
        print(f"Completed contextual fold {held}", flush=True)
    _write(args.output / "run.json", {
        "run_id": run_id, "events": results, "sample_limit": args.sample_limit,
        "parameters": PARAMETERS, "sklearn": sklearn_version, "inputs_sha256": sources,
        "inventory_sha256": _hash(args.output / "inventory.json"),
        "source_sha256": {path.name: _hash(path) for path in (
            Path(__file__), Path(__file__).with_name("contextual.py"), Path(__file__).with_name("precision.py"))},
        "pooled": {name: {"confusion": matrix.tolist(), "metrics": metrics(matrix)} for name, matrix in totals.items()},
    })
    print(f"Completed {run_id}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("raw-root", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--pairs", type=Path)
    parser.add_argument("--development", type=Path, nargs="+")
    parser.add_argument("--test", type=Path)
    parser.add_argument("--sample-limit", type=int, default=1400)
    args = parser.parse_args()
    if (args.pairs and (args.development or args.test)) or (not args.pairs and not (args.development and args.test)):
        parser.error("specify pairs or development and test subsets")
    if args.sample_limit < 6:
        parser.error("sample limit must be at least six")
    run(args)


if __name__ == "__main__":
    main()
