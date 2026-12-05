"""Train a rare-tile candidate and compare it on held-out, unused chips."""

import argparse
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
import shutil
import subprocess
import sys
from uuid import uuid4

import numpy as np
import torch
from torch.utils.data import DataLoader

from floodsight.data.inventory import inventory
from floodsight.data.labels import IGNORE
from floodsight.evaluation.calibration_study import _checked_model
from floodsight.evaluation.confirmation import _load, _windows
from floodsight.evaluation.segmentation import metrics
from floodsight.evaluation.study import _hash, _score, _write
from floodsight.models.losses import segmentation_loss
from floodsight.models.unet import UNet
from floodsight.training.dataset import PatchDataset, fit_normalization, load_patches
from floodsight.training.sampling import StratifiedTiles


RECIPE = {"epochs": 8, "samples_per_epoch": 256, "width": 8, "loss": "combined"}


def _batches(samples, channels, stats, config):
    return DataLoader(PatchDataset(samples, channels, stats), batch_size=config["batch_size"])


def _train(path, train, validation, config, channels):
    stats = fit_normalization(train)
    support = np.array([np.bincount(patch.target[patch.target != IGNORE], minlength=3) for patch in train])
    sampler = StratifiedTiles(support, RECIPE["samples_per_epoch"], config["seed"])
    dataset = PatchDataset(train, channels, stats, seed=config["seed"])
    loader = DataLoader(dataset, batch_size=config["batch_size"], sampler=sampler)
    valid_batches = _batches(validation, channels, stats, config)
    torch.manual_seed(config["seed"])
    model = UNet(len(channels), width=RECIPE["width"]).to(memory_format=torch.channels_last)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config["learning_rate"])
    best_score = -1.0
    histories = []
    for epoch in range(1, RECIPE["epochs"] + 1):
        model.train()
        sampler.epoch = dataset.epoch = epoch
        exposed = support[list(sampler)].sum(axis=0).tolist()
        for images, target in loader:
            optimizer.zero_grad(set_to_none=True)
            scores = model(images.contiguous(memory_format=torch.channels_last))
            loss = segmentation_loss(scores, target, RECIPE["loss"])
            loss.backward()
            optimizer.step()
        score = metrics(_score(model, valid_batches)[0])["macro_iou"]
        histories.append({"validation_macro_iou": score, "sampled_pixel_support": exposed})
        if score > best_score:
            best_score = score
            torch.save({"model": model.state_dict(), "epoch": epoch, "recipe": RECIPE, "config": config,
                        "mean": stats[0].tolist(), "std": stats[1].tolist(),
                        "bands": config["radar_bands"] + config["optical_bands"]}, path)
    selected = torch.load(path, weights_only=True, map_location="cpu")
    model.load_state_dict(selected["model"])
    return model, stats, {"training_tile_pool": len(train), "best_epoch": selected["epoch"],
                          "history": histories, "checkpoint": path.name, "checkpoint_sha256": _hash(path)}


def _run_shard(args):
    historical_file = args.study / "run.json"
    study = _load(historical_file)
    inventory_file = args.study / "inventory.json"
    if _hash(inventory_file) != study["inventory_sha256"]:
        raise ValueError("historical inventory digest differs")
    original = _load(inventory_file)
    subset = _load(args.subset)
    previous = [_load(path) for path in args.exclude]
    used = {chip["chip_id"] for record in [original, *previous] for chip in record["chips"]}
    old_events = {chip["chip_id"]: chip["event_id"] for chip in original["chips"]}
    selected = defaultdict(list)
    for chip in subset["chips"]:
        selected[chip["event_id"]].append(chip["chip_id"])
    fresh_ids = {chip for values in selected.values() for chip in values}
    if (set(selected) != set(old_events.values()) or any(len(values) != 2 for values in selected.values())
            or len(fresh_ids) != len(subset["chips"]) or fresh_ids & used):
        raise ValueError("expected two unused chips per event")
    config = study["config"]
    bands = config["radar_bands"] + config["optical_bands"]
    channels = list(range(len(bands)))
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    output = args.output
    output.mkdir(parents=True)
    run_id = output.name

    history = defaultdict(list)
    for patch in load_patches(args.raw_root, original, sorted(old_events), config):
        history[patch.chip_id].append(patch)
    origins = set(config["sample_origins"])
    results = {}
    pooled = {name: torch.zeros((3, 3), dtype=torch.int64) for name in ("control", "sampled")}
    folds = study["protocols"]["event_holdout"]["folds"]
    for fold in folds[args.worker::args.workers]:
        event = fold["name"]
        if event in {old_events[chip] for chip in fold["train"] + fold["validation"]}:
            raise ValueError(f"event {event} is not held out")
        train = [patch for chip in fold["train"] for patch in history[chip]]
        validation = [patch for chip in fold["validation"] for patch in history[chip]
                      if patch.row in origins and patch.col in origins]
        frozen = fold["variants"]["fused"]
        control, control_stats = _checked_model(args.study / frozen["checkpoint"],
                                                frozen["checkpoint_sha256"], config, bands)
        control_stats = tuple(np.asarray(row, dtype=np.float32) for row in control_stats)
        sampled, sampled_stats, metadata = _train(output / f"{event}-sampled.pth", train, validation,
                                                    config, channels)
        spec = {**subset, "chips": [chip for chip in subset["chips"] if chip["event_id"] == event]}
        checked = inventory(args.raw_root, spec)
        inventory_path = output / f"{event}-inventory.json"
        _write(inventory_path, checked)
        test = _windows(args.raw_root, checked, sorted(selected[event]), config)
        result = {"train_chips": fold["train"], "validation_chips": fold["validation"],
                  "test_chips": sorted(selected[event]), "candidate_training": metadata,
                  "control_checkpoint_sha256": frozen["checkpoint_sha256"],
                  "inventory_sha256": _hash(inventory_path)}
        for name, model, stats in (("control", control, control_stats), ("sampled", sampled, sampled_stats)):
            matrix, _ = _score(model, _batches(test, channels, stats, config))
            pooled[name] += matrix
            result[name] = {"confusion": matrix.tolist(), "metrics": metrics(matrix)}
        results[event] = result
        _write(output / f"{event}.json", result)
        print(f"Completed rare-tile fold: {event}", flush=True)
    _write(output / "run.json", {
        "run_id": run_id, "study_sha256": _hash(historical_file), "subset_sha256": _hash(args.subset),
        "recipe": RECIPE, "config": config, "events": results,
        "source_sha256": {path.relative_to(Path(__file__).parents[1]).as_posix(): _hash(path)
                          for path in sorted(Path(__file__).parents[1].rglob("*.py"))},
        "pooled": {name: {"confusion": matrix.tolist(), "metrics": metrics(matrix)}
                   for name, matrix in pooled.items()},
    })
    print(f"Completed shard {run_id}")


def run(args):
    if args.worker is not None:
        _run_shard(args)
        return
    run_id = f"sampling-{datetime.now(timezone.utc):%Y%m%dT%H%M%SZ}-{uuid4().hex[:8]}"
    output = args.output / run_id
    output.mkdir(parents=True)
    work = [output / "shards" / str(index) for index in range(args.workers)]
    command = [sys.executable, "-m", __spec__.name, *sys.argv[1:]]
    processes = [
        subprocess.Popen([*command, "--output", str(path), "--worker", str(index)])
        for index, path in enumerate(work)
    ]
    statuses = [process.wait() for process in processes]
    if any(status != 0 for status in statuses):
        raise RuntimeError(f"sampling shard failed: {statuses}")

    partial = [_load(path / "run.json") for path in work]
    merged = {key: value for key, value in partial[0].items() if key not in ("run_id", "events", "pooled")}
    for report in partial[1:]:
        if any(report[key] != value for key, value in merged.items()):
            raise ValueError("sampling shards have inconsistent provenance")
    events = {}
    for path, report in zip(work, partial, strict=True):
        for event, row in report["events"].items():
            if event in events:
                raise ValueError(f"duplicate sampling fold: {event}")
            events[event] = row
            for name in (f"{event}.json", f"{event}-inventory.json", row["candidate_training"]["checkpoint"]):
                shutil.copyfile(path / name, output / name)
    expected = {fold["name"] for fold in _load(args.study / "run.json")["protocols"]["event_holdout"]["folds"]}
    if events.keys() != expected:
        raise ValueError("sampling did not complete every fold")
    totals = {name: np.sum([row[name]["confusion"] for row in events.values()], axis=0)
              for name in ("control", "sampled")}
    _write(output / "run.json", {
        **merged, "run_id": run_id, "events": events,
        "runtime": {"device": "cpu", "threads_per_worker": 1, "workers": args.workers,
                    "training_memory_format": "channels_last", "torch": torch.__version__},
        "pooled": {name: {"confusion": matrix.tolist(), "metrics": metrics(matrix)}
                   for name, matrix in totals.items()},
    })
    print(f"Completed {run_id}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("raw-root", "study", "subset", "output"):
        parser.add_argument("--" + arg, type=Path, required=True)
    parser.add_argument("--exclude", type=Path, nargs=2, required=True)
    parser.add_argument("--workers", type=int, choices=range(1, 5), default=4)
    parser.add_argument("--worker", type=int, help=argparse.SUPPRESS)
    run(parser.parse_args())


if __name__ == "__main__":
    main()
