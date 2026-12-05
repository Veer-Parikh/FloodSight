"""Re-evaluate a larger CPU U-Net trained to emphasize difficult pixels."""

import argparse
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader

from floodsight.data.inventory import inventory
from floodsight.data.labels import IGNORE
from floodsight.evaluation.calibration import counts
from floodsight.evaluation.calibration_study import _valid_area
from floodsight.evaluation.confirmation import _load, _windows
from floodsight.evaluation.precision import fit_operating_point, predict
from floodsight.evaluation.precision_study import MIN_PRECISION, MIN_RECALL
from floodsight.evaluation.segmentation import metrics
from floodsight.evaluation.study import _hash, _write
from floodsight.models.unet import UNet
from floodsight.training.dataset import PatchDataset, fit_normalization, load_patches


SEED = 71


def focal_loss(logits, target):
    valid = target != IGNORE
    scores = logits.movedim(1, -1)[valid]
    if scores.numel() == 0:
        return scores.sum()
    y = target[valid]
    log_probability = F.log_softmax(scores, dim=1).gather(1, y[:, None]).squeeze(1)
    weights = scores.new_tensor([1., 3., 1.])[y]
    return (-log_probability * (1 - log_probability.exp()).square() * weights).sum() / weights.sum()


def _training_windows(patches, config):
    rng = np.random.default_rng(SEED)
    origin = set(config["sample_origins"])
    fixed = [patch for patch in patches if patch.row in origin and patch.col in origin]
    remaining = [patch for patch in patches if patch.row not in origin or patch.col not in origin]
    extra = []
    for label, maximum in ((1, 3), (2, 3), (0, 3)):
        eligible = [patch for patch in remaining if (patch.target == label).sum() >= (8 if label == 1 else 64)]
        chosen = set(rng.choice(len(eligible), min(maximum, len(eligible)), replace=False))
        selected = {(eligible[index].row, eligible[index].col) for index in chosen}
        extra.extend(patch for patch in eligible if (patch.row, patch.col) in selected)
        remaining = [patch for patch in remaining if (patch.row, patch.col) not in selected]
    return fixed + extra


@torch.inference_mode()
def _proba(model, batches):
    model.eval()
    return np.concatenate([
        model(images.contiguous(memory_format=torch.channels_last)).softmax(dim=1)
        .movedim(1, -1).reshape(-1, 3).numpy()
        for images, _ in batches
    ])


def _fit(args, output, train, validation, fresh, inner_target, outer_target, config):
    torch.manual_seed(SEED)
    stats = fit_normalization(train)
    channels = list(range(len(stats[0])))
    dataset = PatchDataset(train, channels, stats, seed=SEED)
    batches = DataLoader(dataset, batch_size=24, shuffle=True, generator=torch.Generator().manual_seed(SEED))
    validation_batches = DataLoader(PatchDataset(validation, channels, stats), batch_size=24)
    test_batches = DataLoader(PatchDataset(fresh, channels, stats), batch_size=24)
    model = UNet(len(channels), width=8).to(memory_format=torch.channels_last)
    optimizer = torch.optim.AdamW(model.parameters(), lr=.003)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, args.epochs, eta_min=.0004)
    best_key, history = None, []
    checkpoint = output / "unet.pth"
    for epoch in range(1, args.epochs + 1):
        dataset.epoch = epoch
        model.train()
        for images, target in batches:
            optimizer.zero_grad(set_to_none=True)
            loss = focal_loss(model(images.contiguous(memory_format=torch.channels_last)), target)
            loss.backward()
            optimizer.step()
        schedule.step()
        inner = _proba(model, validation_batches)
        rule = fit_operating_point({"reference": inner[:, 2]}, inner_target, MIN_PRECISION, MIN_RECALL)
        flood_argmax = metrics(counts(inner.argmax(axis=1), inner_target))["classes"][2]["iou"]
        iou = rule["validation"]["iou"] if rule["validation"] else 0
        key = (rule["validation_recall_gate"], rule["validation_precision_gate"], iou, flood_argmax or 0)
        history.append({"epoch": epoch, "rule": rule, "flood_argmax_iou": flood_argmax})
        print(f"{output.name} epoch {epoch} validation gated IoU {iou:.3f}", flush=True)
        if best_key is None or key > best_key:
            best_key = key
            torch.save({"state": model.state_dict(), "bands": config["radar_bands"] + config["optical_bands"],
                        "width": 8, "mean": stats[0].tolist(), "std": stats[1].tolist(),
                        "epoch": epoch, "rule": rule}, checkpoint)
    selection = torch.load(checkpoint, map_location="cpu", weights_only=True)
    model.load_state_dict(selection["state"])
    forecasts = _proba(model, test_batches)
    selected = predict(forecasts, forecasts[:, 2], selection["rule"]["threshold"])
    return {"epoch": selection["epoch"], "rule": selection["rule"], "history": history,
            "checkpoint": checkpoint.name, "sha256": _hash(checkpoint),
            "train_windows": len(train)}, {
        "argmax": counts(forecasts.argmax(axis=1), outer_target),
        "precision": counts(selected, outer_target),
    }


def run(args):
    config = _load(args.config)
    torch.set_num_threads(args.threads)
    torch.use_deterministic_algorithms(True)
    fresh = inventory(args.raw_root, _load(args.test))
    seen = {row["chip_id"] for row in fresh["chips"]}
    development = []
    for source in args.development:
        checked = inventory(args.raw_root, _load(source))
        for row in checked["chips"]:
            if row["chip_id"] in seen:
                raise ValueError("duplicate development or test chip")
            seen.add(row["chip_id"])
            development.append(row)
    inventory_data = {"chips": development}
    run_id = f"retrain-{datetime.now(timezone.utc):%Y%m%dT%H%M%SZ}-{uuid4().hex[:8]}"
    output = args.output / run_id
    output.mkdir(parents=True)
    path = output / "inventory.json"
    _write(path, {"development": development, "test": fresh["chips"]})
    train_events, test_events = defaultdict(list), defaultdict(list)
    for rows, mapping in ((development, train_events), (fresh["chips"], test_events)):
        for row in rows:
            mapping[row["event_id"]].append(row)
    events = sorted(test_events)
    if set(events) != set(train_events):
        raise ValueError("development and test must have the same event coverage")
    training_windows, validation_windows = {}, {}
    fixed = set(config["sample_origins"])
    for event in events:
        training_windows[event], validation_windows[event] = [], []
        for row in train_events[event]:
            try:
                patches = load_patches(args.raw_root, inventory_data, [row["chip_id"]], config)
            except ValueError as exc:
                if str(exc) != "fold contains no eligible patches":
                    raise
                continue
            training_windows[event].extend(_training_windows(patches, config))
            validation_windows[event].extend(patch for patch in patches if patch.row in fixed and patch.col in fixed)
    print(f"Prepared training tiles for {len(events)} events", flush=True)
    totals, results = {}, {}
    for index, event in enumerate(events):
        if args.events and event not in args.events:
            continue
        remaining = events[index + 1:] + events[:index]
        inner_events = remaining[:2]
        fit_events = remaining[2:]
        train = [patch for name in fit_events for patch in training_windows[name]]
        inner = [patch for name in inner_events for patch in validation_windows[name]]
        test_chips = test_events[event]
        ids = [row["chip_id"] for row in test_chips]
        test = _windows(args.raw_root, fresh, ids, config)
        output_fold = output / event
        output_fold.mkdir()
        record, matrices = _fit(args, output_fold, train, inner, test,
                                _valid_area(inner, {"chips": [row for name in inner_events
                                                              for row in train_events[name]]})[0],
                                _valid_area(test, {"chips": test_chips})[0], config)
        for mode, matrix in matrices.items():
            totals[mode] = totals.get(mode, np.zeros((3, 3), dtype=np.int64)) + matrix
        results[event] = {"training_events": fit_events, "validation_events": inner_events,
                          "test_chips": ids, "training": record,
                          "evaluation": {mode: {"confusion": matrix.tolist(), "metrics": metrics(matrix)}
                                         for mode, matrix in matrices.items()}}
        _write(output_fold / "result.json", results[event])
    _write(output / "run.json", {"run_id": run_id, "events": results, "torch": str(torch.__version__),
                                "inventory_sha256": _hash(path), "source_sha256": _hash(Path(__file__)),
                                "inputs_sha256": {source.name: _hash(source) for source in
                                                  (*args.development, args.test, args.config)},
                                "epochs": args.epochs, "threads": args.threads, "seed": SEED,
                                "pooled": {mode: {"confusion": matrix.tolist(), "metrics": metrics(matrix)}
                                           for mode, matrix in totals.items()}})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for option in ("raw-root", "output", "test", "config"):
        parser.add_argument("--" + option, type=Path, required=True)
    parser.add_argument("--development", type=Path, nargs="+", required=True)
    parser.add_argument("--epochs", type=int, default=6, choices=range(1, 21))
    parser.add_argument("--threads", type=int, default=4, choices=range(1, 9))
    parser.add_argument("--events", nargs="+")
    run(parser.parse_args())


if __name__ == "__main__":
    main()
