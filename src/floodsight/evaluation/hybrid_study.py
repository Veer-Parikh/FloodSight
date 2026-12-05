"""Verify flood preservation and permanent-water recovery on a fresh event holdout."""

import argparse
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

import numpy as np
import torch

from floodsight.data.inventory import inventory
from floodsight.evaluation.calibration import counts
from floodsight.evaluation.calibration_study import _checked_model, _logits, _valid_area
from floodsight.evaluation.confirmation import _load, _windows
from floodsight.evaluation.hybrid import fit_threshold, keep_flood, permanent_score
from floodsight.evaluation.segmentation import metrics
from floodsight.evaluation.study import _hash, _write
from floodsight.models.unet import UNet


def _scores(control, specialist, samples, normalizations, config):
    base = _logits({"control": control}, samples, normalizations[0], config)["control"]
    rare = _logits({"specialist": specialist}, samples, normalizations[1], config)["specialist"]
    return base.argmax(axis=1), rare.argmax(axis=1), permanent_score(rare)


def run(args):
    original_run, sampled_run = args.study / "run.json", args.sampled / "run.json"
    study, sampling = _load(original_run), _load(sampled_run)
    if sampling["study_sha256"] != _hash(original_run):
        raise ValueError("sampling run is tied to another study")
    inventory_file = args.study / "inventory.json"
    if _hash(inventory_file) != study["inventory_sha256"]:
        raise ValueError("historical training inventory changed")
    original, incoming = _load(inventory_file), _load(args.subset)
    used = {chip["chip_id"] for data in [original, *map(_load, args.exclude)] for chip in data["chips"]}
    events = defaultdict(list)
    for chip in incoming["chips"]:
        events[chip["event_id"]].append(chip)
    selected = {chip["chip_id"] for chip in incoming["chips"]}
    if (set(events) != set(sampling["events"]) or any(len(rows) != 2 for rows in events.values())
            or len(selected) != len(incoming["chips"]) or selected & used):
        raise ValueError("expected two untouched chips per evaluated event")
    config = study["config"]
    bands = config["radar_bands"] + config["optical_bands"]
    torch.set_num_threads(config["threads"])
    torch.use_deterministic_algorithms(True)
    output = args.output / f"hybrid-{datetime.now(timezone.utc):%Y%m%dT%H%M%SZ}-{uuid4().hex[:8]}"
    output.mkdir(parents=True)
    results = {}
    totals = defaultdict(lambda: np.zeros((3, 3), dtype=np.int64))
    for fold in study["protocols"]["event_holdout"]["folds"]:
        event = fold["name"]
        reference = fold["variants"]["fused"]
        sampler = sampling["events"][event]
        if sampler["train_chips"] != fold["train"] or sampler["validation_chips"] != fold["validation"]:
            raise ValueError(f"specialist membership differs for {event}")
        metadata = sampler["candidate_training"]
        control, control_stats = _checked_model(args.study / reference["checkpoint"],
                                                reference["checkpoint_sha256"], config, bands)
        sampled_path = args.sampled / metadata["checkpoint"]
        if _hash(sampled_path) != metadata["checkpoint_sha256"]:
            raise ValueError(f"specialist checkpoint digest differs for {event}")
        saved = torch.load(sampled_path, weights_only=True, map_location="cpu")
        if saved["config"] != config or saved["bands"] != bands or saved["recipe"] != sampling["recipe"]:
            raise ValueError(f"specialist metadata differs for {event}")
        specialist = UNet(len(bands), width=saved["recipe"]["width"])
        specialist.load_state_dict(saved["model"])
        stats = [tuple(np.asarray(values, dtype=np.float32) for values in pair)
                 for pair in (control_stats, (saved["mean"], saved["std"]))]
        calibration = _windows(args.raw_root, original, fold["validation"], config)
        labels = np.concatenate([patch.target.ravel() for patch in calibration])
        before, _, score = _scores(control, specialist, calibration, stats, config)
        threshold = fit_threshold(before, score, labels)
        validated = metrics(counts(keep_flood(before, score, threshold), labels))

        checked = inventory(args.raw_root, {**incoming, "chips": events[event]})
        inventory_path = output / f"{event}-inventory.json"
        _write(inventory_path, checked)
        ids = sorted(chip["chip_id"] for chip in events[event])
        samples = _windows(args.raw_root, checked, ids, config)
        labels, _ = _valid_area(samples, checked)
        base, rare, score = _scores(control, specialist, samples, stats, config)
        hybrid = keep_flood(base, score, threshold)
        if not np.array_equal(hybrid == 2, base == 2):
            raise RuntimeError("hybrid changed a protected flood decision")
        variants = {}
        for name, prediction in (("control", base), ("specialist", rare), ("hybrid", hybrid)):
            matrix = counts(prediction, labels)
            totals[name] += matrix
            variants[name] = {"metrics": metrics(matrix), "confusion": matrix.tolist()}
        results[event] = {
            "test_chips": ids, "validation_chips": fold["validation"], "threshold": threshold,
            "validation_metrics": validated, "variants": variants,
            "inventory_sha256": _hash(inventory_path),
            "control_checkpoint_sha256": reference["checkpoint_sha256"],
            "specialist_checkpoint_sha256": metadata["checkpoint_sha256"],
        }
        _write(output / f"{event}.json", results[event])
        print(f"Completed protected flood fold: {event}", flush=True)
    _write(output / "run.json", {
        "run_id": output.name, "events": results, "subset_sha256": _hash(args.subset),
        "study_sha256": _hash(original_run), "sampling_sha256": _hash(sampled_run),
        "pooled": {name: {"metrics": metrics(matrix), "confusion": matrix.tolist()}
                   for name, matrix in totals.items()},
        "source_sha256": {path.name: _hash(path) for path in (
            Path(__file__), Path(__file__).with_name("hybrid.py"), Path(__file__).with_name("calibration_study.py")
        )},
    })
    print(f"Completed {output.name}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("study", "sampled", "raw-root", "subset", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--exclude", type=Path, nargs=3, required=True)
    run(parser.parse_args())


if __name__ == "__main__":
    main()
