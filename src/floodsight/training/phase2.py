"""Run the CPU modality, loss and encoder comparisons on a frozen split."""

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import platform
from uuid import uuid4

import numpy as np
import rasterio
import torch
import torchvision
from torch.utils.data import DataLoader

from floodsight.data.splits import event_split
from floodsight.evaluation.segmentation import confusion, metrics
from floodsight.models.losses import segmentation_loss
from floodsight.models.resnet_unet import ResNetUNet
from floodsight.models.unet import UNet
from floodsight.training.dataset import PatchDataset, fit_normalization, load_patches


def _json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def _write(path, value):
    path.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n",
                    encoding="utf-8")


def _sha(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def _log(event, **fields):
    print(json.dumps({"timestamp": datetime.now(timezone.utc).isoformat(),
                      "level": "INFO", "event": event, **fields}), flush=True)


def _model(encoder, bands, config, weights=None):
    if encoder == "unet":
        return UNet(len(bands), width=config["unet_width"])
    return ResNetUNet(len(bands), [bands.index(name) for name in ("B4", "B3", "B2")], weights)


@torch.inference_mode()
def _validate(model, loader, loss_name):
    model.eval()
    counts = torch.zeros((3, 3), dtype=torch.int64)
    losses = []
    for image, labels in loader:
        logits = model(image)
        losses.append(segmentation_loss(logits, labels, loss_name).item())
        counts += confusion(logits.argmax(dim=1), labels)
    return float(np.mean(losses)), metrics(counts)


def _train(output, config, comparison, train, validation, normalization, weights):
    modality, loss_name, encoder = comparison
    radar, optical = config["radar_bands"], config["optical_bands"]
    bands = radar + optical
    indexes = {
        "radar": list(range(len(radar))),
        "optical": list(range(len(radar), len(bands))),
        "fused": list(range(len(bands))),
    }[modality]
    bands = [bands[index] for index in indexes]
    seed = config["seed"]
    tag = f"{modality}-{loss_name}-{encoder}"
    torch.manual_seed(seed)
    model = _model(encoder, bands, config, weights if encoder == "resnet-pretrained" else None)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config["learning_rate"])
    train_data = PatchDataset(train, indexes, normalization, seed=seed)
    val_data = PatchDataset(validation, indexes, normalization)
    train_loader = DataLoader(train_data, batch_size=config["batch_size"], shuffle=True,
                              generator=torch.Generator().manual_seed(seed))
    val_loader = DataLoader(val_data, batch_size=config["batch_size"])
    best_score = -1.0
    history = []
    checkpoint = output / (tag + ".pth")
    _log("phase2.model.started", variant=tag)
    for epoch in range(1, config["epochs"] + 1):
        model.train()
        train_data.epoch = epoch
        losses = []
        for image, labels in train_loader:
            optimizer.zero_grad(set_to_none=True)
            loss = segmentation_loss(model(image), labels, loss_name)
            loss.backward()
            optimizer.step()
            losses.append(loss.item())
        val_loss, scores = _validate(model, val_loader, loss_name)
        score = scores["macro_iou"]
        row = {"epoch": epoch, "train_loss": float(np.mean(losses)), "val_loss": val_loss,
               "val_macro_iou": score}
        if not all(np.isfinite(value) for value in row.values()):
            raise ValueError(f"nonfinite training result: {tag} epoch {epoch}")
        history.append(row)
        _log("phase2.epoch.complete", variant=tag, **row)
        if score > best_score:
            best_score, best_epoch, best_metrics = score, epoch, scores
            torch.save({"model": model.state_dict(), "epoch": epoch, "bands": bands,
                        "variant": tag, "config": config}, checkpoint)
    saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
    model.load_state_dict(saved["model"])
    if _validate(model, val_loader, loss_name)[1] != best_metrics:
        raise RuntimeError(f"checkpoint replay differed: {tag}")
    result = {
        "modality": modality, "loss": loss_name, "encoder": encoder, "bands": bands,
        "parameters": sum(parameter.numel() for parameter in model.parameters()),
        "best_epoch": best_epoch, "validation": best_metrics, "history": history,
        "checkpoint": checkpoint.name, "checkpoint_sha256": _sha(checkpoint),
    }
    _write(output / (tag + ".json"), result)
    return tag, result


def run(args):
    config, inventory, split = map(_json, (args.config, args.inventory, args.split))
    declared_folds = {name: fold["event_ids"] for name, fold in split["folds"].items()}
    if event_split(inventory, declared_folds) != split:
        raise ValueError("split does not match the provided inventory")
    if _sha(args.weights) != config["resnet_weights_sha256"]:
        raise ValueError("pretrained weight digest differs from configuration")
    weights = torch.load(args.weights, map_location="cpu", weights_only=True)
    torch.set_num_threads(config["threads"])
    torch.use_deterministic_algorithms(True)
    train, validation = [
        load_patches(args.raw_root, inventory, split["folds"][name]["chip_ids"], config)
        for name in ("train", "validation")
    ]
    normalization = fit_normalization(train)
    run_id = f"phase2-{datetime.now(timezone.utc):%Y%m%dT%H%M%SZ}-{uuid4().hex[:8]}"
    output = args.output / run_id
    output.mkdir(parents=True)
    summary = {
        "run_id": run_id, "base_commit": args.base_commit, "config": config,
        "config_sha256": _sha(args.config), "release": split["release"],
        "inventory_sha256": split["inventory_sha256"], "split_sha256": split["split_sha256"],
        "runtime": {"device": "cpu", "python": platform.python_version(),
                    "torch": torch.__version__, "torchvision": torchvision.__version__,
                    "numpy": np.__version__, "rasterio": rasterio.__version__},
        "source_sha256": {
            path.relative_to(Path(__file__).parents[1]).as_posix(): _sha(path)
            for path in sorted(Path(__file__).parents[1].rglob("*.py"))
        },
        "folds": {
            name: {**split["folds"][name], "patches": len(patches)}
            for name, patches in (("train", train), ("validation", validation))
        },
        "normalization": {"mean": normalization[0].tolist(), "std": normalization[1].tolist(),
                          "bands": config["radar_bands"] + config["optical_bands"]},
        "variants": {},
    }
    _log("phase2.run.started", run_id=run_id, train_patches=len(train), val_patches=len(validation))
    comparisons = [
        (modality, loss_name, "unet")
        for modality in ("radar", "optical", "fused")
        for loss_name in ("ce", "dice", "combined")
    ] + [("fused", "combined", encoder) for encoder in ("resnet-random", "resnet-pretrained")]
    for comparison in comparisons:
        name, result = _train(output, config, comparison, train, validation, normalization, weights)
        summary["variants"][name] = result
    _write(output / "run.json", summary)
    _log("phase2.run.complete", run_id=run_id, variants=len(comparisons))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("raw-root", "inventory", "split", "config", "weights", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--base-commit", required=True)
    run(parser.parse_args())


if __name__ == "__main__":
    main()
