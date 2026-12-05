"""Train matched CPU comparisons over the complete Phase 3 event sample."""

import argparse
from collections import defaultdict
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import platform
from uuid import uuid4

import numpy as np
import rasterio
import torch
from torch.utils.data import DataLoader

from floodsight.data.labels import IGNORE
from floodsight.data.inventory import inventory as build_inventory
from floodsight.evaluation.area import Grid
from floodsight.evaluation.holdout import _write_raster
from floodsight.evaluation.segmentation import confusion, metrics
from floodsight.evaluation.study_split import study_folds
from floodsight.models.losses import segmentation_loss
from floodsight.models.unet import UNet
from floodsight.training.dataset import Patch, PatchDataset, fit_normalization, load_patches


def _write(path, value):
    path.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")


def _hash(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def _subset(patch, size):
    for row in range(0, patch.target.shape[0], size):
        for col in range(0, patch.target.shape[1], size):
            region = np.s_[row:row + size, col:col + size]
            mask = patch.target[region]
            if (mask != IGNORE).any():
                yield Patch(patch.chip_id, patch.row + row, patch.col + col,
                            patch.image[:, region[0], region[1]], mask)


@torch.inference_mode()
def _score(model, loader, patches=None, rasters=None):
    model.eval()
    counts = torch.zeros((3, 3), dtype=torch.int64)
    by_chip = defaultdict(lambda: torch.zeros_like(counts))
    offset = 0
    for images, targets in loader:
        predictions = model(images).argmax(dim=1)
        counts += confusion(predictions, targets)
        if patches is not None:
            for index, patch in enumerate(patches[offset:offset + len(images)]):
                prediction, target = predictions[index], targets[index]
                by_chip[patch.chip_id] += confusion(prediction, target)
                if rasters is not None:
                    image, labels = rasters[patch.chip_id]
                    height, width = target.shape
                    region = np.s_[patch.row:patch.row + height, patch.col:patch.col + width]
                    image[region] = torch.where(target == IGNORE, IGNORE, prediction).numpy()
                    labels[region] = target.numpy()
        offset += len(images)
    return counts, by_chip


def _fit(output, config, fold, cache, names, normalization, tag, skip, grids, keep_rasters):
    train, validation, test = [[patch for chip in fold[key] for patch in cache[chip]]
                               for key in ("train", "validation", "test")]
    channels = [names["all"].index(name) for name in names[tag]]
    seed = config["seed"]
    batch = config["batch_size"]
    train_data = PatchDataset(train, channels, normalization, seed=seed)
    train_loader = DataLoader(train_data, batch_size=batch, shuffle=True,
                              generator=torch.Generator().manual_seed(seed))
    validation_loader = DataLoader(PatchDataset(validation, channels, normalization), batch_size=batch)
    test_loader = DataLoader(PatchDataset(test, channels, normalization), batch_size=batch)
    torch.manual_seed(seed)
    model = UNet(len(channels), width=config["width"], skip_connections=skip)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config["learning_rate"])
    history = []
    best_score = -1.0
    checkpoint = output / f"{tag}.pth"
    for epoch in range(1, config["epochs"] + 1):
        model.train()
        train_data.epoch = epoch
        for images, targets in train_loader:
            optimizer.zero_grad(set_to_none=True)
            loss = segmentation_loss(model(images), targets, "dice")
            loss.backward()
            optimizer.step()
        counts, _ = _score(model, validation_loader)
        score = metrics(counts)["macro_iou"]
        if score is None:
            raise ValueError(f"{fold['name']}: empty validation footprint")
        history.append(score)
        if score > best_score:
            best_score, best_epoch = score, epoch
            torch.save({"model": model.state_dict(), "epoch": epoch, "fold": fold, "config": config,
                        "bands": names[tag], "skip_connections": skip,
                        "mean": normalization[0].tolist(), "std": normalization[1].tolist(),
                        "normalization_bands": names["all"]}, checkpoint)
    model.load_state_dict(torch.load(checkpoint, weights_only=True, map_location="cpu")["model"])

    rasters = None
    if keep_rasters:
        rasters = {chip: tuple(np.full(grids[chip].shape, IGNORE, dtype=np.uint8) for _ in range(2))
                   for chip in fold["test"]}
    counts, per_chip = _score(model, test_loader, test, rasters)
    chips = {}
    for chip in fold["test"]:
        chip_counts = per_chip[chip]
        record = {"confusion": chip_counts.tolist(), "metrics": metrics(chip_counts)}
        if rasters is not None:
            path = output / (chip + ".tif")
            _write_raster(path, grids[chip], *rasters[chip])
            record["raster"] = path.relative_to(output.parents[1]).as_posix()
        chips[chip] = record
    return {
        "confusion": counts.tolist(), "metrics": metrics(counts), "chips": chips,
        "patches": {"train": len(train), "validation": len(validation), "test": len(test)},
        "best_epoch": best_epoch, "validation_history": history,
        "checkpoint": checkpoint.relative_to(output.parents[1]).as_posix(),
        "checkpoint_sha256": _hash(checkpoint),
    }


def _pool(rows):
    counts = np.sum(rows, axis=0)
    return {"confusion": counts.tolist(), "metrics": metrics(counts)}


def run(args):
    config, subset = [json.loads(path.read_text(encoding="utf-8")) for path in (args.config, args.subset)]
    torch.set_num_threads(config["threads"])
    torch.use_deterministic_algorithms(True)
    run_id = f"phase3-study-{datetime.now(timezone.utc):%Y%m%dT%H%M%SZ}-{uuid4().hex[:8]}"
    output = args.output / run_id
    output.mkdir(parents=True)
    manifest = build_inventory(args.raw_root, subset)
    inventory_path = output / "inventory.json"
    _write(inventory_path, manifest)
    indexed = {chip["chip_id"]: chip for chip in manifest["chips"]}
    grids = {chip: Grid(**row["grid"]) for chip, row in indexed.items()}
    names = {
        "radar": config["radar_bands"], "optical": config["optical_bands"],
        "all": config["radar_bands"] + config["optical_bands"],
    }
    names.update(fused=names["all"], no_skip=names["all"], small_patch=names["all"],
                 no_swir=[band for band in names["all"] if band not in ("B11", "B12")])
    origins = set(config["sample_origins"])
    regular = defaultdict(list)
    small = defaultdict(list)
    for patch in load_patches(args.raw_root, manifest, sorted(indexed), config):
        if patch.row in origins and patch.col in origins:
            regular[patch.chip_id].append(patch)
            small[patch.chip_id].extend(_subset(patch, config["small_patch_size"]))
    report = {
        "run_id": run_id, "release": manifest["release"],
        "config": config, "inventory_sha256": _hash(inventory_path), "subset_sha256": _hash(args.subset),
        "source_sha256": {path.relative_to(Path(__file__).parents[1]).as_posix(): _hash(path)
                          for path in sorted(Path(__file__).parents[1].rglob("*.py"))},
        "runtime": {"device": "cpu", "python": platform.python_version(), "torch": torch.__version__,
                    "numpy": np.__version__, "rasterio": rasterio.__version__},
        "protocols": {},
    }
    for protocol, tags in (
        ("event_holdout", ("fused", "radar", "optical", "no_skip", "no_swir", "small_patch")),
        ("chip_diagnostic", ("fused",)),
    ):
        folds = study_folds(manifest["chips"], config["seed"], diagnostic=protocol == "chip_diagnostic")
        aggregates = defaultdict(lambda: defaultdict(list))
        for fold in folds:
            directory = output / protocol / fold["name"]
            directory.mkdir(parents=True)
            normalization = fit_normalization([patch for chip in fold["train"] for patch in regular[chip]])
            fold["variants"] = {}
            for tag in tags:
                record = _fit(directory, config, fold, small if tag == "small_patch" else regular,
                              names, normalization, tag, tag != "no_skip", grids,
                              protocol == "event_holdout" and tag == "fused")
                fold["variants"][tag] = record
                for chip, result in record["chips"].items():
                    aggregates[tag][indexed[chip]["event_id"]].append(result["confusion"])
            _write(directory / "fold.json", fold)
            print(json.dumps({"event": "phase3.fold.complete", "protocol": protocol, "fold": fold["name"]}),
                  flush=True)
        report["protocols"][protocol] = {
            "folds": folds,
            "variants": {
                tag: {"events": {event: _pool(counts) for event, counts in events.items()},
                      "pooled": _pool([item for counts in events.values() for item in counts])}
                for tag, events in aggregates.items()
            },
        }
    _write(output / "run.json", report)
    print(json.dumps({"event": "phase3.study.complete", "run_id": run_id}), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("raw-root", "subset", "config", "output"):
        parser.add_argument("--" + arg, required=True, type=Path)
    run(parser.parse_args())


if __name__ == "__main__":
    main()
