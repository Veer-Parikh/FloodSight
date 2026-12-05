"""Compare threshold and U-Net models on the same Phase 3 pixel footprint."""

import argparse
from collections import defaultdict
from datetime import datetime, timezone
import json
from pathlib import Path
from uuid import uuid4

import numpy as np
import torch
from torch.utils.data import DataLoader

from floodsight.baselines.water import fit as fit_water, ndwi
from floodsight.data.labels import IGNORE
from floodsight.evaluation.calibration import counts
from floodsight.evaluation.calibration_study import _checked_model
from floodsight.evaluation.confirmation import _load, _windows
from floodsight.evaluation.segmentation import metrics
from floodsight.evaluation.study import _fit, _hash, _write
from floodsight.training.dataset import PatchDataset, fit_normalization


def shared_target(patches, bands):
    """Retain the existing label mask and apply the threshold baselines' input mask."""
    vh, green, nir = (np.concatenate([patch.image[bands.index(name)].ravel() for patch in patches])
                      for name in ("VH", "B3", "B8"))
    index = ndwi(green, nir)
    target = np.concatenate([patch.target.ravel() for patch in patches])
    return vh, index, np.where(np.isfinite(vh) & np.isfinite(index), target, IGNORE)


def surface_water_counts(prediction, target):
    """Merge permanent water and floodwater into a single surface-water class."""
    valid = target != IGNORE
    codes = 2 * (target[valid] > 0) + (prediction[valid] > 0)
    return np.bincount(codes, minlength=4).reshape(2, 2)


def optical_missing(images, channels):
    """Replace selected normalized channels with zero, equivalent to the training mean."""
    result = images.clone()
    result[:, channels] = 0
    return result


@torch.inference_mode()
def _predict(root, record, config, selected, all_bands, patches, perturb):
    model, normalization = _checked_model(root / record["checkpoint"], record["checkpoint_sha256"],
                                          config, selected)
    channels = [all_bands.index(name) for name in selected]
    means = tuple(np.asarray(values, dtype=np.float32) for values in normalization)
    test_loader = DataLoader(PatchDataset(patches, channels, means), batch_size=config["batch_size"])
    optical = [index for index, name in enumerate(selected) if name in config["optical_bands"]]
    clean, missing = [], []
    for images, _ in test_loader:
        clean.append(model(images).argmax(dim=1).numpy().ravel())
        if perturb and optical:
            missing.append(model(optical_missing(images, optical)).argmax(dim=1).numpy().ravel())
    reference = np.concatenate(clean)
    return reference, np.concatenate(missing) if missing else reference


def _summarize(matrix):
    return {"confusion": matrix.tolist(), "metrics": metrics(matrix)}


def _add(total, name, matrix):
    if name not in total:
        total[name] = np.zeros_like(matrix)
    total[name] += matrix


def _validate_fold(fold, indexed, event_holdout):
    roles = [set(fold[role]) for role in ("train", "validation", "test")]
    if set.union(*roles) != set(indexed) or sum(map(len, roles)) != len(indexed):
        raise ValueError(f"{fold['name']}: chip roles must form an exclusive partition")
    if event_holdout:
        event_ids = [{indexed[chip]["event_id"] for chip in part} for part in roles]
        if len(set.union(*event_ids)) != sum(map(len, event_ids)) or event_ids[2] != {fold["name"]}:
            raise ValueError(f"{fold['name']}: event roles must be exclusive")


def _fold(study_root, output, fold, protocol, config, groups, cache, indexed):
    held_out = protocol == "event_holdout"
    _validate_fold(fold, indexed, held_out)
    training, test = [[patch for chip in fold[role] for patch in cache[chip]] for role in ("train", "test")]
    bands = groups["all"]
    train_vh, train_ndwi, train_target = shared_target(training, bands)
    thresholds = fit_water(train_vh, train_ndwi, np.where(train_target == IGNORE, IGNORE, train_target > 0))
    test_vh, test_ndwi, target = shared_target(test, bands)
    binary = {"vh_threshold": surface_water_counts(test_vh <= thresholds["vh_db"], target),
              "ndwi_threshold": surface_water_counts(test_ndwi >= thresholds["ndwi"], target)}
    flood, missing_flood, sources = {}, {}, {}
    missing_binary = {"vh_threshold": binary["vh_threshold"]} if held_out else {}
    for name in ("radar", "optical", "fused"):
        record = fold["variants"].get(name)
        root = study_root
        if record is None:
            root = output.parents[1]
            record = _fit(output, config, fold, cache, groups, fit_normalization(training), name, True, None, False)
        clean, deprived = _predict(root, record, config, groups[name], bands, test, held_out)
        binary[name] = surface_water_counts(clean, target)
        flood[name] = counts(clean, target)
        if held_out:
            missing_binary[name] = surface_water_counts(deprived, target)
            missing_flood[name] = counts(deprived, target)
        sources[name] = {"source": "phase3" if root == study_root else "closeout", "record": record["checkpoint"],
                         "sha256": record["checkpoint_sha256"], "best_epoch": record["best_epoch"],
                         "validation_history": record["validation_history"]}
    tables = {"surface_water": binary, "three_class": flood,
              "without_optical_surface_water": missing_binary, "without_optical_three_class": missing_flood}
    details = {key: fold[key] for key in ("name", "train", "validation", "test")}
    details.update(thresholds=thresholds, checkpoints=sources,
                   shared_pixels=int(np.count_nonzero(target != IGNORE)),
                   ndwi_excluded_pixels=int(sum(np.count_nonzero(patch.target != IGNORE) for patch in test)
                                            - np.count_nonzero(target != IGNORE)))
    return details, tables


def run(args):
    study_path, inventory_path = args.study / "run.json", args.study / "inventory.json"
    study = _load(study_path)
    if _hash(inventory_path) != study["inventory_sha256"]:
        raise ValueError("Phase 3 inventory changed")
    inventory = _load(inventory_path)
    indexed = {row["chip_id"]: row for row in inventory["chips"]}
    config = study["config"]
    torch.set_num_threads(args.threads)
    torch.use_deterministic_algorithms(True)
    groups = {"radar": config["radar_bands"], "optical": config["optical_bands"]}
    groups["all"] = groups["fused"] = groups["radar"] + groups["optical"]
    cache = defaultdict(list)
    for patch in _windows(args.raw_root, inventory, sorted(indexed), config):
        cache[patch.chip_id].append(patch)
    run_id = f"roadmap-{datetime.now(timezone.utc):%Y%m%dT%H%M%SZ}-{uuid4().hex[:8]}"
    output = args.output / run_id
    output.mkdir(parents=True)
    results = {}
    for protocol in ("event_holdout", "chip_diagnostic"):
        totals, details = defaultdict(dict), []
        for fold in study["protocols"][protocol]["folds"]:
            folder = output / protocol / fold["name"]
            folder.mkdir(parents=True)
            summary, tables = _fold(args.study, folder, fold, protocol, config, groups, cache, indexed)
            summary.update({key: {name: _summarize(matrix) for name, matrix in models.items()}
                            for key, models in tables.items() if models})
            for key, models in tables.items():
                for name, matrix in models.items():
                    _add(totals[key], name, matrix)
            _write(folder / "fold.json", summary)
            details.append(summary)
            print(json.dumps({"event": "roadmap.fold.complete", "protocol": protocol, "fold": fold["name"]}),
                  flush=True)
        results[protocol] = {"folds": details, "pooled": {
            key: {name: _summarize(matrix) for name, matrix in models.items()} for key, models in totals.items()
        }}
    _write(output / "run.json", {
        "run_id": run_id, "coverage": "original sampled windows restricted to shared finite VH and NDWI",
        "binary_definition": "permanent water or candidate floodwater",
        "optical_perturbation": "replace all optical inputs with their training means",
        "study_sha256": _hash(study_path), "inventory_sha256": _hash(inventory_path),
        "protocols": results, "source_sha256": _hash(Path(__file__)), "threads": args.threads,
    })
    print(json.dumps({"event": "roadmap.complete", "run_id": run_id}), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("raw-root", "study", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--threads", type=int, choices=range(1, 9), default=4)
    run(parser.parse_args())


if __name__ == "__main__":
    main()
