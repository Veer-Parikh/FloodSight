"""Validate and evaluate the pinned Phase 1 subset entirely on CPU."""

import argparse
import base64
from collections import defaultdict
from datetime import datetime, timezone
import hashlib
from html import escape
import json
from pathlib import Path
import platform
from uuid import uuid4

import numpy as np
import rasterio
from rasterio.io import MemoryFile

from floodsight.baselines.water import evaluate, fit, ndwi
from floodsight.data.inventory import inventory
from floodsight.data.labels import derive
from floodsight.data.splits import event_split


def _read(root, product, names):
    with rasterio.Env(GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR"), rasterio.open(
        root / product["path"], GEOREF_SOURCES="INTERNAL"
    ) as raster:
        for name, description in zip(product["bands"], raster.descriptions, strict=True):
            if description and product["bands"][0] not in {"water", "permanent"} and name != description:
                raise ValueError(f"unexpected band description in {product['path']}: {description}")
        indexes = [product["bands"].index(name) + 1 for name in names]
        return raster.read(indexes, masked=True)


def _display(bands):
    image = np.zeros(bands.shape, dtype=np.uint8)
    for index, band in enumerate(bands):
        values = np.ma.asarray(band, dtype=float).filled(np.nan)
        valid = np.isfinite(values)
        if valid.any():
            low, high = np.percentile(values[valid], [2, 98])
            if high > low:
                image[index][valid] = np.clip((values[valid] - low) / (high - low), 0, 1) * 255
    return image


def _png(image, title):
    with MemoryFile(ext=".png") as memory:
        with memory.open(driver="PNG", width=image.shape[2], height=image.shape[1],
                         count=image.shape[0], dtype="uint8",
                         transform=rasterio.Affine.translation(100, 100)) as raster:
            raster.write(image)
        encoded = base64.b64encode(memory.read()).decode("ascii")
    return f'<figure><img src="data:image/png;base64,{encoded}" alt="{title}"><figcaption>{title}</figcaption></figure>'


def _gallery_row(chip_id, radar, optical, target):
    radar_display = _display(radar)
    rgb = _display(optical[[0, 1, 2]])
    false_color = _display(optical[[4, 3, 0]])
    overlay = rgb.copy()
    for value, color in ((1, (36, 207, 230)), (2, (38, 92, 255)), (255, (95, 95, 95))):
        mask = target == value
        tint = np.asarray(color)[:, None]
        overlay[:, mask] = (rgb[:, mask] * 0.35 + tint * 0.65).astype(np.uint8)
    panels = (
        (radar_display[0:1], "VV"), (radar_display[1:2], "VH"), (rgb, "RGB"),
        (false_color, "SWIR / NIR / red"), (overlay, "Three-class proxy overlay"),
    )
    return f"<h2>{escape(chip_id)}</h2><section>" + "".join(_png(*panel) for panel in panels) + "</section>"


def _write_json(path, data):
    path.write_text(json.dumps(data, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")


def _stack(chips):
    return [np.ma.concatenate([chip[index].ravel() for chip in chips]) for index in range(3)]


def run(root, spec_path, out_root):
    spec = json.loads(spec_path.read_text(encoding="utf-8"))
    manifest = inventory(root, spec)
    split = event_split(manifest, spec["folds"])
    run_id = f"phase1-{datetime.now(timezone.utc):%Y%m%dT%H%M%SZ}-{uuid4().hex[:8]}"
    output = out_root / run_id
    output.mkdir(parents=True)
    chips = {}
    rows = []
    counts = defaultdict(lambda: np.zeros(256, dtype=np.int64))
    conflicts = defaultdict(int)
    observed = {"hand": set(), "permanent": set()}

    for chip in manifest["chips"]:
        chip_id, event = chip["chip_id"], chip["event_id"]
        products = chip["products"]
        radar = _read(root, products["radar"], ["VV", "VH"])
        optical = _read(root, products["optical"], ["B4", "B3", "B2", "B8", "B11"])
        hand = _read(root, products["water"], ["water"])[0]
        permanent = _read(root, products["permanent"], ["permanent"])[0]
        for name, raw in (("hand", hand), ("permanent", permanent)):
            observed[name].update(map(int, np.unique(raw.compressed())))
        target = derive(hand, permanent)
        counts[event] += np.bincount(target.ravel(), minlength=256)
        conflicts[event] += int(np.ma.filled((hand == 0) & (permanent == 1), False).sum())
        chips[chip_id] = (radar[1], ndwi(optical[1], optical[3]), hand)
        rows.append(_gallery_row(chip_id, radar, optical, target))

    thresholds = fit(*_stack([chips[key] for key in split["folds"]["train"]["chip_ids"]]))
    metrics = {
        name: evaluate(thresholds, *_stack([chips[key] for key in fold["chip_ids"]]))
        for name, fold in split["folds"].items()
    }
    event_metrics = {
        event: evaluate(thresholds, *_stack([
            chips[chip["chip_id"]] for chip in manifest["chips"] if chip["event_id"] == event
        ])) for event in counts
    }
    labels = {
        event: {
            "land": int(total[0]), "permanent_water": int(total[1]),
            "floodwater_proxy": int(total[2]), "ignored": int(total[255]),
            "dry_permanent_conflicts": conflicts[event],
        } for event, total in counts.items()
    }
    report = {
        "run_id": run_id, "release": manifest["release"],
        "inventory_sha256": split["inventory_sha256"], "split_sha256": split["split_sha256"],
        "subset_spec_sha256": hashlib.sha256(spec_path.read_bytes()).hexdigest(),
        "thresholds": thresholds, "metrics": metrics, "event_metrics": event_metrics,
        "class_counts": labels, "observed_label_codes": {k: sorted(v) for k, v in observed.items()},
        "runtime": {"device": "cpu", "python": platform.python_version(), "numpy": np.__version__,
                    "rasterio": rasterio.__version__},
        "source_sha256": {
            path.relative_to(Path(__file__).parents[1]).as_posix(): hashlib.sha256(path.read_bytes()).hexdigest()
            for path in sorted(Path(__file__).parents[1].rglob("*.py"))
        },
    }
    _write_json(output / "inventory.json", manifest)
    _write_json(output / "split.json", split)
    (output / "gallery.html").write_text(
        '<!doctype html><html lang="en"><meta charset="utf-8"><title>FloodSight study chips</title>'
        '<style>body{font:16px system-ui;margin:2rem}section{display:flex;flex-wrap:wrap}'
        'figure{margin:0 1rem 1rem 0}img{width:180px;max-width:100%;display:block}</style>'
        '<h1>Sen1Floods11 study chips</h1><p>Cyan indicates permanent water, blue indicates '
        'candidate floodwater and gray indicates ignored pixels.</p>' + "".join(rows) + "</html>",
        encoding="utf-8",
    )
    _write_json(output / "run.json", report)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-root", type=Path, required=True)
    parser.add_argument("--spec", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    report = run(args.raw_root, args.spec, args.output)
    print(json.dumps({"event": "phase1.complete", "run_id": report["run_id"],
                      "split_sha256": report["split_sha256"]}))


if __name__ == "__main__":
    main()
