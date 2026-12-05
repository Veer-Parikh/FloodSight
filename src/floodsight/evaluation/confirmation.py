"""Compare class-balanced CPU training with the frozen fused Phase 3 models."""

import argparse
from collections import defaultdict
from datetime import datetime, timezone
import json
from pathlib import Path
import platform
from uuid import uuid4

import numpy as np
import rasterio
import torch
from torch.utils.data import DataLoader

from floodsight.data.inventory import inventory
from floodsight.data.labels import IGNORE
from floodsight.evaluation.segmentation import metrics
from floodsight.evaluation.study import _hash, _score, _write
from floodsight.models.balanced import balanced_loss, inverse_frequency_weights
from floodsight.models.unet import UNet
from floodsight.training.dataset import PatchDataset, fit_normalization, load_patches


def _load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def _windows(root, manifest, chip_ids, config):
    origins = set(config["sample_origins"])
    return [patch for patch in load_patches(root, manifest, chip_ids, config)
            if patch.row in origins and patch.col in origins]


def _train(output, train, validation, stats, config, epochs, channels):
    pixels = np.zeros(3, dtype=np.int64)
    for patch in train:
        pixels += np.bincount(patch.target[patch.target != IGNORE], minlength=3)
    weights = inverse_frequency_weights(torch.from_numpy(pixels))
    seed, batch = config["seed"], config["batch_size"]
    torch.manual_seed(seed)
    model = UNet(len(channels), width=config["width"])
    optimizer = torch.optim.AdamW(model.parameters(), lr=config["learning_rate"])
    dataset = PatchDataset(train, channels, stats, seed=seed)
    train_batches = DataLoader(dataset, batch_size=batch, shuffle=True,
                               generator=torch.Generator().manual_seed(seed))
    validation_batches = DataLoader(PatchDataset(validation, channels, stats), batch_size=batch)
    best = -1.0
    history = []
    for epoch in range(1, epochs + 1):
        dataset.epoch = epoch
        model.train()
        for images, target in train_batches:
            optimizer.zero_grad(set_to_none=True)
            loss = balanced_loss(model(images), target, weights)
            loss.backward()
            optimizer.step()
        score = metrics(_score(model, validation_batches)[0])["macro_iou"]
        history.append(score)
        if score > best:
            best = score
            torch.save({"model": model.state_dict(), "epoch": epoch, "config": config,
                        "loss": "weighted_ce_plus_dice", "weights": weights.tolist(),
                        "bands": config["radar_bands"] + config["optical_bands"],
                        "mean": stats[0].tolist(), "std": stats[1].tolist()}, output)
    selected = torch.load(output, weights_only=True, map_location="cpu")
    model.load_state_dict(selected["model"])
    return model, {"epoch": selected["epoch"], "class_weights": weights.tolist(),
                   "training_support": pixels.tolist(), "inner_validation_history": history,
                   "checkpoint_sha256": _hash(output)}


def run(args):
    historical_path = args.study / "run.json"
    historical = _load(historical_path)
    original_inventory = args.study / "inventory.json"
    if _hash(original_inventory) != historical["inventory_sha256"]:
        raise ValueError("historical training inventory differs from run manifest")
    original = _load(original_inventory)
    config = historical["config"]
    incoming = _load(args.subset)
    if incoming["bands"] != {
        name: original["chips"][0]["products"][name]["bands"]
        for name in incoming["bands"]
    }:
        raise ValueError("confirmation band order differs from the historical inventory")
    folds = historical["protocols"]["event_holdout"]["folds"]
    test = defaultdict(list)
    for chip in incoming["chips"]:
        test[chip["event_id"]].append(chip["chip_id"])
    old_events = {chip["chip_id"]: chip["event_id"] for chip in original["chips"]}
    if (set(test) != {fold["name"] for fold in folds} or any(len(ids) != 2 for ids in test.values())
            or set(old_events).intersection(chip for ids in test.values() for chip in ids)):
        raise ValueError("confirmation requires two fresh chips for every held-out event")

    torch.set_num_threads(config["threads"])
    torch.use_deterministic_algorithms(True)
    output = args.output / f"confirmation-{datetime.now(timezone.utc):%Y%m%dT%H%M%SZ}-{uuid4().hex[:8]}"
    output.mkdir(parents=True)
    historical_patches = defaultdict(list)
    for patch in _windows(args.raw_root, original, sorted(old_events), config):
        historical_patches[patch.chip_id].append(patch)
    results = {}
    pooled = {name: torch.zeros((3, 3), dtype=torch.int64) for name in ("control", "candidate")}
    bands = config["radar_bands"] + config["optical_bands"]
    channels = list(range(len(bands)))
    for fold in folds:
        event = fold["name"]
        if event in {old_events[chip] for chip in fold["train"] + fold["validation"]}:
            raise ValueError(f"event leaked into training or validation: {event}")
        train, validation = [[patch for chip in fold[key] for patch in historical_patches[chip]]
                             for key in ("train", "validation")]
        stats = fit_normalization(train)
        baseline = fold["variants"]["fused"]
        path = args.study / baseline["checkpoint"]
        if _hash(path) != baseline["checkpoint_sha256"]:
            raise ValueError(f"control checkpoint changed: {event}")
        saved = torch.load(path, weights_only=True, map_location="cpu")
        control = UNet(len(channels), width=config["width"])
        control.load_state_dict(saved["model"])
        if saved["mean"] != stats[0].tolist() or saved["std"] != stats[1].tolist() or saved["bands"] != bands:
            raise ValueError(f"frozen training normalization or bands differ: {event}")

        candidate_path = output / f"{event}-balanced.pth"
        candidate, provenance = _train(candidate_path, train, validation, stats, config, 8, channels)
        spec = {**incoming, "chips": [chip for chip in incoming["chips"] if chip["event_id"] == event]}
        checked = inventory(args.raw_root, spec)
        _write(output / f"{event}-inventory.json", checked)
        fresh = _windows(args.raw_root, checked, sorted(test[event]), config)
        samples = DataLoader(PatchDataset(fresh, channels, stats), batch_size=config["batch_size"])
        result = {"chips": sorted(test[event]), "patches": len(fresh),
                  "inventory_sha256": _hash(output / f"{event}-inventory.json"),
                  "candidate_training": {**provenance, "checkpoint": candidate_path.name},
                  "control_checkpoint_sha256": baseline["checkpoint_sha256"]}
        for name, model in (("control", control), ("candidate", candidate)):
            counts, _ = _score(model, samples)
            pooled[name] += counts
            result[name] = {"metrics": metrics(counts), "confusion": counts.tolist()}
        results[event] = result
        _write(output / f"{event}.json", result)
        print(json.dumps({"event": "confirmation.fold.complete", "held_out": event}), flush=True)
    report = {
        "run_id": output.name, "control_study": historical["run_id"],
        "control_study_sha256": _hash(historical_path), "subset_sha256": _hash(args.subset),
        "config": config, "candidate_epochs": 8, "source_sha256": {
            path.relative_to(Path(__file__).parents[1]).as_posix(): _hash(path)
            for path in sorted(Path(__file__).parents[1].rglob("*.py"))
        },
        "runtime": {"device": "cpu", "python": platform.python_version(),
                    "torch": torch.__version__, "numpy": np.__version__, "rasterio": rasterio.__version__},
        "events": results, "pooled": {name: {"metrics": metrics(counts), "confusion": counts.tolist()}
                                     for name, counts in pooled.items()},
    }
    _write(output / "run.json", report)
    print(json.dumps({"event": "confirmation.complete", "run_id": output.name}), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for option in ("raw-root", "study", "subset", "output"):
        parser.add_argument("--" + option, type=Path, required=True)
    run(parser.parse_args())


if __name__ == "__main__":
    main()
