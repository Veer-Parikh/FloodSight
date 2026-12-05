"""Evaluate frozen CPU checkpoints on the event-disjoint test fold."""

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
from rasterio.transform import Affine
import torch
from torch.utils.data import DataLoader

from floodsight.data.labels import IGNORE
from floodsight.data.splits import event_split
from floodsight.evaluation.area import Coverage, Grid, flood_area
from floodsight.evaluation.segmentation import confusion, metrics
from floodsight.models.unet import UNet
from floodsight.training.dataset import PatchDataset, load_patches


def select_variants(variants):
    """Choose one small U-Net per modality using Phase 2 validation only."""
    selected = []
    for modality in ("radar", "optical", "fused"):
        candidates = [
            (name, record["validation"]["macro_iou"]) for name, record in variants.items()
            if record["modality"] == modality and record["encoder"] == "unet"
        ]
        if not candidates:
            raise ValueError(f"no eligible validation checkpoint for {modality}")
        selected.append(min(candidates, key=lambda pair: (-pair[1], pair[0]))[0])
    return selected


def _sha(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def _get_models(manifest, root):
    result = {}
    for name in select_variants(manifest["variants"]):
        record = manifest["variants"][name]
        if record["checkpoint"] != name + ".pth":
            raise ValueError(f"invalid checkpoint filename for {name}")
        checkpoint = root / record["checkpoint"]
        if _sha(checkpoint) != record["checkpoint_sha256"]:
            raise ValueError(f"checkpoint digest mismatch for {name}")
        saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
        config = manifest["config"]
        expected = {"variant": name, "epoch": record["best_epoch"],
                    "bands": record["bands"], "config": config}
        if any(saved[key] != value for key, value in expected.items()):
            raise ValueError(f"checkpoint metadata mismatch for {name}")
        model = UNet(len(record["bands"]), width=config["unet_width"])
        model.load_state_dict(saved["model"])
        result[name] = model.eval()
    return result


@torch.inference_mode()
def _predict(model, patches, grid, bands, manifest):
    normalization = manifest["normalization"]
    indices = [normalization["bands"].index(band) for band in bands]
    stats = tuple(np.asarray(normalization[key], dtype=np.float32) for key in ("mean", "std"))
    dataset = PatchDataset(patches, indices, stats)
    loader = DataLoader(dataset, batch_size=manifest["config"]["batch_size"])
    prediction = np.full(grid.shape, IGNORE, dtype=np.uint8)
    offset = 0
    for images, _ in loader:
        predictions = model(images).argmax(dim=1).numpy()
        for patch, patch_prediction in zip(patches[offset:offset + len(images)], predictions, strict=True):
            height, width = patch.target.shape
            prediction[patch.row:patch.row + height, patch.col:patch.col + width] = patch_prediction
        offset += len(images)
    return prediction


def _write_raster(path, grid, prediction, target):
    with rasterio.open(
        path, "w", driver="GTiff", width=grid.width, height=grid.height, count=2,
        dtype="uint8", nodata=IGNORE, crs=grid.crs, transform=Affine(*grid.transform), compress="deflate",
    ) as raster:
        raster.write(prediction, 1)
        raster.write(target, 2)
        raster.set_band_description(1, "prediction")
        raster.set_band_description(2, "proxy_target")


def _combine(results):
    counts = sum((counts for counts, _ in results), torch.zeros((3, 3), dtype=torch.int64))
    return {
        "chips": len(results),
        "confusion": counts.tolist(),
        "metrics": metrics(counts),
        "area": {key: sum(area[key] for _, area in results) for key in (
            "valid_km2", "labeled_flood_km2", "predicted_flood_km2"
        )},
    }


def run(args):
    inventory, split, phase2 = [
        json.loads(path.read_text(encoding="utf-8")) for path in (args.inventory, args.split, args.phase2)
    ]
    folds = {name: fold["event_ids"] for name, fold in split["folds"].items()}
    if event_split(inventory, folds) != split:
        raise ValueError("split does not match the inventory")
    if any(phase2[key] != split[key] for key in ("inventory_sha256", "split_sha256")):
        raise ValueError("Phase 2 run uses a different inventory or split")
    for fold in ("train", "validation"):
        if any(phase2["folds"][fold][key] != value for key, value in split["folds"][fold].items()):
            raise ValueError(f"Phase 2 membership differs for {fold}")

    torch.set_num_threads(phase2["config"]["threads"])
    torch.use_deterministic_algorithms(True)
    models = _get_models(phase2, args.checkpoints)
    held_out = set(split["folds"]["test"]["chip_ids"])
    chips = sorted((chip for chip in inventory["chips"] if chip["chip_id"] in held_out),
                   key=lambda chip: (chip["event_id"], chip["chip_id"]))
    run_id = f"phase3-holdout-{datetime.now(timezone.utc):%Y%m%dT%H%M%SZ}-{uuid4().hex[:8]}"
    output = args.output / run_id
    output.mkdir(parents=True)
    for name in models:
        (output / name).mkdir()

    patches_by_chip = defaultdict(list)
    for patch in load_patches(args.raw_root, inventory, sorted(held_out), phase2["config"]):
        patches_by_chip[patch.chip_id].append(patch)

    coverage = defaultdict(Coverage)
    variants = {name: defaultdict(list) for name in models}
    chip_records = []
    for chip in chips:
        chip_id, event = chip["chip_id"], chip["event_id"]
        if not chip_id or Path(chip_id).name != chip_id or chip_id in {".", ".."}:
            raise ValueError(f"invalid chip identifier: {chip_id!r}")
        grid = Grid(**chip["grid"])
        patches = patches_by_chip[chip_id]
        target = np.full(grid.shape, IGNORE, dtype=np.uint8)
        for patch in patches:
            height, width = patch.target.shape
            target[patch.row:patch.row + height, patch.col:patch.col + width] = patch.target
        valid = target != IGNORE
        unique = coverage[event].claim(grid, valid)
        target[~unique] = IGNORE
        per_chip = {"chip_id": chip_id, "event_id": event, "patches": len(patches),
                    "overlap_pixels_excluded": int(valid.sum() - unique.sum()), "variants": {}}

        for name, model in models.items():
            bands = phase2["variants"][name]["bands"]
            prediction = _predict(model, patches, grid, bands, phase2)
            prediction[~unique] = IGNORE
            counts = confusion(torch.from_numpy(prediction).long(), torch.from_numpy(target).long())
            area = flood_area(grid, target, prediction)
            variants[name][event].append((counts, area))
            relative = Path(name) / (chip_id + ".tif")
            _write_raster(output / relative, grid, prediction, target)
            per_chip["variants"][name] = {"raster": relative.as_posix(), "metrics": metrics(counts), "area": area}
        chip_records.append(per_chip)

    report = {
        "run_id": run_id,
        "phase2_run_id": phase2["run_id"],
        "phase2_manifest_sha256": _sha(args.phase2),
        "inventory_sha256": split["inventory_sha256"],
        "split_sha256": split["split_sha256"],
        "evaluation_fold": split["folds"]["test"],
        "runtime": {"device": "cpu", "python": platform.python_version(),
                    "torch": torch.__version__, "numpy": np.__version__, "rasterio": rasterio.__version__},
        "source_sha256": {name: _sha(Path(__file__).with_name(name)) for name in ("area.py", "holdout.py")},
        "chips": chip_records,
        "variants": {
            name: {
                "checkpoint_sha256": phase2["variants"][name]["checkpoint_sha256"],
                "validation_macro_iou": phase2["variants"][name]["validation"]["macro_iou"],
                "events": {event: _combine(rows) for event, rows in events.items()},
                "pooled": _combine([row for rows in events.values() for row in rows]),
            }
            for name, events in variants.items()
        },
    }
    (output / "run.json").write_text(
        json.dumps(report, allow_nan=False, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(json.dumps({"timestamp": datetime.now(timezone.utc).isoformat(), "level": "INFO",
                      "event": "phase3.holdout.complete", "run_id": run_id, "chips": len(chips)}))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("raw-root", "inventory", "split", "phase2", "checkpoints", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    run(parser.parse_args())


if __name__ == "__main__":
    main()
