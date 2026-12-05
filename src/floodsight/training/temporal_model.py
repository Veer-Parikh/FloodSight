"""Fit a reusable CPU radar-history model from the designated development chips."""

import argparse
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
from sklearn import __version__ as sklearn_version
from sklearn.ensemble import HistGradientBoostingClassifier

from floodsight.data.temporal_pair import BANDS
from floodsight.evaluation.confirmation import _load
from floodsight.evaluation.contextual_study import OPTICAL, PARAMETERS, _collect, _paired_data
from floodsight.evaluation.study import _hash, _write


def run(args):
    development, _, pairs, sources = _paired_data(args)
    chronology = _load(args.pairs / "pairs.json")
    if chronology.get("allow_cross_platform_history"):
        raise ValueError("the reference model requires same-platform history")
    model_name = "rtc_temporal"
    fit = [_collect(args.raw_root, chip, pairs[chip["chip_id"]], True, 1400) for chip in development]
    features = np.concatenate([row.train[model_name] for row in fit])
    labels = np.concatenate([row.train_target for row in fit])
    if set(np.unique(labels)) != {0, 1, 2}:
        raise ValueError("the production recipe requires training examples of each class")
    model = HistGradientBoostingClassifier(**PARAMETERS)
    model.fit(features, labels, sample_weight=np.asarray([1., 2., 1.])[labels])
    args.output.mkdir(parents=True, exist_ok=False)
    checkpoint = args.output / "radar-history.joblib"
    joblib.dump(model, checkpoint, compress=3)
    _write(args.output / "release.json", {
        "utc": datetime.now(timezone.utc).isoformat(), "checkpoint": checkpoint.name,
        "checkpoint_sha256": _hash(checkpoint), "inputs_sha256": sources,
        "training_chips": sorted(chip["chip_id"] for chip in development),
        "training_events": sorted({chip["event_id"] for chip in development}),
        "training_class_support": np.bincount(labels, minlength=3).tolist(),
        "parameters": PARAMETERS, "source_sha256": _hash(Path(__file__)), "sklearn": sklearn_version,
        "radar_bands": BANDS, "optical_bands": OPTICAL,
        "same_platform_only": True, "decision": "highest_scored_class",
        "assessment": "full-development checkpoint; generalization is measured using separate held-out fold models",
    })
    print(f"Fitted reference checkpoint on {len(development)} development chips")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("raw-root", "pairs", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    run(parser.parse_args())


if __name__ == "__main__":
    main()
