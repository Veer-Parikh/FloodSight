"""Score the frozen fused U-Net on a temporal study's paired test footprint."""

import argparse
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch

from floodsight.evaluation.calibration import counts
from floodsight.evaluation.confirmation import _load
from floodsight.evaluation.contextual_study import _collect, _labels, _paired_data
from floodsight.evaluation.precision_confirmation import _frozen_scores
from floodsight.evaluation.segmentation import metrics
from floodsight.evaluation.study import _hash, _write


def run(args):
    path = args.temporal / "run.json"
    challenger = _load(path)
    _, incoming, paired, sources = _paired_data(args)
    if sources != challenger["inputs_sha256"]:
        raise ValueError("radar artifacts belong to a different comparison")
    indexed = {chip["chip_id"]: chip for chip in incoming}
    study_path = args.study / "run.json"
    frozen = _load(study_path)
    folds = {r["name"]: r for r in frozen["protocols"]["event_holdout"]["folds"]}
    torch.set_num_threads(2)
    results = {}
    pooled = np.zeros((3, 3), dtype=np.int64)
    for event, row in challenger["events"].items():
        ids = row["test_chips"]
        chips = [indexed[chip_id] for chip_id in ids]
        rows = [_collect(args.raw_root, chip, paired[chip["chip_id"]], False, 0) for chip in chips]
        target = _labels(rows)
        record = folds[event]["variants"]["fused"]
        scores = _frozen_scores(args.raw_root, {"chips": chips}, ids, args.study, record, frozen["config"], rows)
        matrix = counts(scores.argmax(axis=1), target)
        reference = row["evaluation"]["rtc_temporal_argmax"]["confusion"]
        if (matrix.sum(axis=1) != np.asarray(reference).sum(axis=1)).any():
            raise ValueError(f"unmatched scored coverage for {event}")
        pooled += matrix
        results[event] = {"confusion": matrix.tolist(), "metrics": metrics(matrix),
                          "test_chips": ids, "fused_checkpoint_sha256": record["checkpoint_sha256"]}
        print(f"Scored frozen reference for {event} on paired pixels", flush=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    _write(args.output, {"utc": datetime.now(timezone.utc).isoformat(), "events": results,
                         "pooled": {"confusion": pooled.tolist(), "metrics": metrics(pooled)},
                         "temporal_sha256": _hash(path), "pairs_sha256": sources["pairs"],
                         "frozen_sha256": _hash(study_path), "source_sha256": _hash(Path(__file__))})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("raw-root", "pairs", "temporal", "study", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    run(parser.parse_args())


if __name__ == "__main__":
    main()
