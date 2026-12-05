"""Acquire comparable Sentinel-1 RTC before/after features on the label grid."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import date, datetime, timedelta, timezone
import json
from pathlib import Path
from shutil import copyfile

import numpy as np
import rasterio
from rasterio.errors import RasterioError
from rasterio.transform import Affine

from floodsight.data.inventory import inventory
from floodsight.data.pre_event import candidates, chip_bounds, search_items
from floodsight.data.radar_probe import _sign, aligned_raster
from floodsight.data.temporal import Observation, summarize_history
from floodsight.evaluation.study import _hash, _write


BANDS = ("current_VV_dB", "current_VH_dB", "earlier_VV_dB", "earlier_VH_dB",
         "VV_change_dB", "VH_change_dB", "earlier_valid_days")
SOURCE = "https://planetarycomputer.microsoft.com/api/stac/v1/collections/sentinel-1-rtc"


def build_pair(current, history, cutoff):
    if cutoff.utcoffset() is None:
        raise ValueError("chronology cutoff must include a timezone")
    if current.acquired.utcoffset() is None or current.acquired < cutoff:
        raise ValueError("the current observation must follow the chronology cutoff")
    earlier = [Observation(item.item_id, item.acquired,
                           np.where(item.vv_vh > 0, item.vv_vh, np.nan)) for item in history]
    median, support = summarize_history(earlier, cutoff)
    if current.vv_vh.shape != median.shape:
        raise ValueError("current observation and earlier observations have different grids")
    valid = np.isfinite(median).all(axis=0) & np.isfinite(current.vv_vh).all(axis=0)
    valid &= (current.vv_vh > 0).all(axis=0)
    current_db = 10 * np.log10(np.where(valid, current.vv_vh, np.nan))
    earlier_db = 10 * np.log10(np.where(valid, median, np.nan))
    return np.concatenate((current_db, earlier_db, current_db - earlier_db,
                           np.where(valid, support, np.nan)[None])).astype(np.float32)


def _read_scene(scene, grid):
    planes, source = [], {}
    for band in ("vv", "vh"):
        values, metadata = aligned_raster(_sign(scene["assets"][band]), grid)
        if (metadata["source_dtype"], metadata["source_scale"], metadata["source_offset"]) != (
                "float32", 1.0, 0.0):
            raise ValueError("unexpected radiometric encoding")
        planes.append(values)
        source[band] = metadata
    return Observation(scene["item_id"], datetime.fromisoformat(scene["datetime"]), np.stack(planes)), source


def _days(scenes, maximum):
    dates = set()
    for scene in scenes:
        day = datetime.fromisoformat(scene["datetime"]).astimezone(timezone.utc).date()
        if day not in dates:
            yield scene
            dates.add(day)
        if len(dates) >= maximum:
            break


def choose_history(scenes, metadata, platform, allow_cross_platform):
    def from_platform(name):
        return list(_days((scene for scene in scenes
                           if metadata[scene["item_id"]].get("platform") == name
                           and metadata[scene["item_id"]].get("sar:instrument_mode") == "IW"), 3))

    same = from_platform(platform)
    if len(same) >= 2:
        return same
    alternates = {"SENTINEL-1A": "SENTINEL-1B", "SENTINEL-1B": "SENTINEL-1A"}
    if allow_cross_platform and platform in alternates:
        alternative = from_platform(alternates[platform])
        if len(alternative) >= 2:
            return alternative
    return []


def _pair(chip, record, chronology, output, allow_cross_platform):
    bounds = chip_bounds(chip["grid"])
    reference = date.fromisoformat(record["radar_reference_date"])
    cutoff = datetime.fromisoformat(chronology["cutoff_utc"])
    start, end = cutoff.date() - timedelta(days=120), reference + timedelta(days=1)
    state, orbit = record["orbit_state"], record["relative_orbit"]
    items = search_items(bounds, state, orbit, start, end)
    by_id = {item["id"]: item["properties"] for item in items}
    observed = candidates(items, bounds, state, orbit, reference, end)
    earlier = candidates(items, bounds, state, orbit, start, cutoff.date())
    for scene in observed:
        platform = by_id[scene["item_id"]].get("platform")
        mode = by_id[scene["item_id"]].get("sar:instrument_mode")
        if not platform or mode != "IW":
            continue
        selected = choose_history(earlier, by_id, platform, allow_cross_platform)
        if not selected:
            continue
        current, metadata = _read_scene(scene, chip["grid"])
        acquired = [_read_scene(item, chip["grid"]) for item in selected]
        values = build_pair(current, [item for item, _ in acquired], cutoff)
        coverage = float(np.isfinite(values).all(axis=0).mean())
        if coverage < .8:
            continue
        grid = chip["grid"]
        target = output / f"{chip['chip_id']}.tif"
        temporary = target.with_suffix(".tmp.tif")
        with rasterio.open(temporary, "w", driver="GTiff", crs=grid["crs"],
                           transform=Affine(*grid["transform"]), width=grid["width"], height=grid["height"],
                           count=len(BANDS), dtype="float32", nodata=np.nan, compress="deflate") as raster:
            raster.write(values)
            raster.descriptions = BANDS
        temporary.replace(target)
        return {"artifact": target.name, "sha256": _hash(target), "paired_fraction": coverage,
                "orbit_state": state, "relative_orbit": orbit, "platform": platform,
                "current": {"item_id": scene["item_id"], "utc": scene["datetime"], "source_bands": metadata},
                "history_platform": by_id[selected[0]["item_id"]]["platform"],
                "earlier": [{"item_id": item.item_id, "utc": item.acquired.isoformat(), "source_bands": meta}
                            for item, meta in acquired]}
    return {"reason": "missing comparable observed scene or earlier history with at least 80% paired coverage"}


def _guarded_pair(chip, record, chronology, output, allow_cross_platform):
    for attempt in range(2):
        try:
            return _pair(chip, record, chronology, output, allow_cross_platform)
        except (OSError, RasterioError) as exc:
            failure = type(exc).__name__
    # Source exceptions can include signed URLs.
    return {"reason": f"source read failed after retry ({failure})"}


def _reuse(args, chronologies, chips):
    if args.reuse is None:
        return {}
    if args.reuse.resolve() == args.output.resolve():
        raise ValueError("reuse source and output must be different directories")
    manifests = args.reuse / "pairs.json", args.reuse / "inventory.json"
    prior = json.loads(manifests[0].read_bytes())
    if (_hash(manifests[1]) != prior["inventory_sha256"]
            or prior["input_sha256"]["catalog"] != _hash(args.catalog)):
        raise ValueError("reused acquisition inventory or catalog does not match")
    indexed = {row["chip_id"]: row for row in json.loads(manifests[1].read_bytes())["chips"]}
    reused = {}
    for chip in chips:
        chip_id, event = chip["chip_id"], chip["event_id"]
        record = prior["chips"].get(chip_id, {})
        if ("artifact" not in record or indexed[chip_id] != chip
                or prior["chronologies"][event] != chronologies[event]
                or (not args.allow_cross_platform_history
                    and record.get("history_platform", record["platform"]) != record["platform"])):
            continue
        source = args.reuse / record["artifact"]
        if _hash(source) != record["sha256"]:
            raise ValueError(f"reused radar artifact changed for {chip_id}")
        copyfile(source, args.output / record["artifact"])
        reused[chip_id] = {**record, "history_platform": record.get("history_platform", record["platform"]), "reused": True}
    return reused


def run(args):
    chronologies = json.loads(args.chronologies.read_bytes())
    metadata = json.loads(args.catalog.read_bytes())["events"]
    partitions = {}
    chips = []
    for role, path in (("development", args.development), ("test", args.test)):
        payload = json.loads(path.read_bytes())
        selected = [row for row in payload["chips"] if row["event_id"] in chronologies]
        for row in selected:
            chip_id = row["chip_id"]
            if chip_id in partitions:
                raise ValueError("development and test chips overlap")
            partitions[chip_id] = role
        chips.extend(inventory(args.raw_root, {**payload, "chips": selected})["chips"])
    args.output.mkdir(parents=True, exist_ok=True)
    _write(args.output / "inventory.json", {"chips": chips})
    results = {}
    reused = _reuse(args, chronologies, chips)
    with ThreadPoolExecutor(max_workers=args.workers) as executor:
        tasks = {chip["chip_id"]: executor.submit(
            _guarded_pair, chip, metadata[chip["event_id"]], chronologies[chip["event_id"]],
            args.output, args.allow_cross_platform_history
        ) for chip in chips if chip["chip_id"] not in reused}
        for chip in chips:
            chip_id, event = chip["chip_id"], chip["event_id"]
            acquired = reused[chip_id] if chip_id in reused else tasks[chip_id].result()
            results[chip_id] = {**acquired, "event": event, "partition": partitions[chip_id]}
            print(json.dumps({"event": "temporal_pair.chip", "chip": chip_id,
                              "paired": "artifact" in results[chip_id]}), flush=True)
    report = {"chips": results, "chronologies": chronologies, "source": SOURCE, "bands": BANDS,
              "inventory_sha256": _hash(args.output / "inventory.json"),
              "input_sha256": {name: _hash(getattr(args, name)) for name in (
                  "chronologies", "catalog", "development", "test")},
              "source_sha256": _hash(Path(__file__))}
    report["allow_cross_platform_history"] = args.allow_cross_platform_history
    if args.reuse:
        report["input_sha256"]["reused_pairs"] = _hash(args.reuse / "pairs.json")
    _write(args.output / "pairs.json", report)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("raw-root", "development", "test", "catalog", "chronologies", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--workers", type=int, choices=range(1, 9), default=4)
    parser.add_argument("--reuse", type=Path)
    parser.add_argument("--allow-cross-platform-history", action="store_true")
    run(parser.parse_args())


if __name__ == "__main__":
    main()
