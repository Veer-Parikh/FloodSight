"""Build a provenance-checked temporal baseline for one documented event."""

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path

import numpy as np
import rasterio
from rasterio.errors import RasterioError
from rasterio.transform import Affine

from floodsight.data.radar_probe import _sign, aligned_raster
from floodsight.data.temporal import Observation, summarize_history


def run(inventory_file, catalog_file, chronology_file, output):
    inputs = {str(path.name): path.read_bytes()
              for path in (inventory_file, catalog_file, chronology_file)}
    inventory, catalog, chronology = [json.loads(raw) for raw in inputs.values()]
    if hashlib.sha256(inputs[inventory_file.name]).hexdigest() != catalog["inventory_sha256"]:
        raise ValueError("catalog belongs to a different chip inventory")
    event = chronology["event"]
    cutoff = datetime.fromisoformat(chronology["conservative_pre_episode_cutoff_utc"])
    record = catalog["events"][event]
    chip = next(row for row in inventory["chips"] if row["chip_id"] == record["chip_id"])
    grid = chip["grid"]
    observations, provenance = [], []
    days = set()
    for scene in record["scenes"]:
        acquired = datetime.fromisoformat(scene["datetime"])
        day = acquired.astimezone(timezone.utc).date()
        if acquired >= cutoff or day in days:
            continue
        bands, sources = [], {}
        for band in ("vv", "vh"):
            try:
                values, sources[band] = aligned_raster(_sign(scene["assets"][band]), grid)
            except (OSError, RasterioError) as exc:
                raise RuntimeError(f"Temporal scene read failed for {event} {band} ({type(exc).__name__})") from None
            bands.append(values)
        days.add(day)
        observations.append(Observation(scene["item_id"], acquired, np.stack(bands)))
        provenance.append({"id": scene["item_id"], "acquired": scene["datetime"], "sources": sources})
        if len(observations) == 3:
            break
    median, support = summarize_history(observations, cutoff)
    valid = np.isfinite(median).all(axis=0)
    if not valid.any():
        raise ValueError("no pixels have repeated temporal coverage")
    output.mkdir(parents=True, exist_ok=True)
    raster = output / f"{chip['chip_id']}-pre-episode.tif"
    with rasterio.open(raster, "w", driver="GTiff", crs=grid["crs"],
                       transform=Affine(*grid["transform"]), width=grid["width"], height=grid["height"],
                       count=3, dtype="float32", nodata=np.nan, compress="deflate") as handle:
        handle.write(np.concatenate((median, support[None].astype(np.float32))))
        handle.descriptions = ("earlier_VV_median_source_units", "earlier_VH_median_source_units",
                               "joint_valid_earlier_observations")
    report = {
        "event": event, "chip_id": chip["chip_id"], "chronology": chronology,
        "observations": provenance, "repeated_valid_pixels": int(valid.sum()), "pixels": int(valid.size),
        "artifact": raster.name, "artifact_sha256": hashlib.sha256(raster.read_bytes()).hexdigest(),
        "input_sha256": {name: hashlib.sha256(raw).hexdigest() for name, raw in inputs.items()},
    }
    (output / "pilot.json").write_text(json.dumps(report, sort_keys=True, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"event": event, "scenes": len(observations), "repeated_valid_pixels": int(valid.sum())}))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("inventory", "catalog", "chronology", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    run(*(vars(parser.parse_args())[name] for name in ("inventory", "catalog", "chronology", "output")))


if __name__ == "__main__":
    main()
