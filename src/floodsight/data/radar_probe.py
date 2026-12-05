"""Pull bounded, chip-aligned windows from earlier Sentinel-1 RTC scenes."""

import argparse
from functools import lru_cache
import hashlib
import json
from pathlib import Path
from time import sleep
from urllib.error import HTTPError, URLError
from urllib.parse import quote, urlsplit
from urllib.request import urlopen

import numpy as np
import rasterio
from rasterio.enums import Resampling
from rasterio.errors import RasterioError
from rasterio.transform import Affine
from rasterio.vrt import WarpedVRT


TOKEN = "https://planetarycomputer.microsoft.com/api/sas/v1/token"


def aligned_raster(path, grid):
    """Read one band in source units on the target grid with missing values masked."""
    transform = Affine(*grid["transform"])
    with rasterio.Env(GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR", GDAL_HTTP_TIMEOUT="30"), rasterio.open(path) as source:
        provenance = {"source_crs": source.crs.to_string(), "source_dtype": source.dtypes[0],
                      "source_scale": source.scales[0], "source_offset": source.offsets[0]}
        with WarpedVRT(source, crs=grid["crs"], transform=transform, width=grid["width"],
                       height=grid["height"], dtype="float32", nodata=np.nan,
                       resampling=Resampling.bilinear) as view:
            values = view.read(1, masked=True).filled(np.nan)
    values[~np.isfinite(values)] = np.nan
    return values, provenance


@lru_cache(maxsize=8)
def _container_token(account, container):
    request = f"{TOKEN}/{quote(account, safe='')}/{quote(container, safe='')}"
    for attempt in range(3):
        try:
            with urlopen(request, timeout=35) as response:
                return json.load(response)["token"]
        except (URLError, TimeoutError) as error:
            if isinstance(error, HTTPError) and error.code not in (429, 500, 502, 503, 504):
                raise
            if attempt == 2:
                raise
            sleep(2 ** attempt)


def _sign(href):
    url = urlsplit(href)
    if url.scheme != "https" or not (url.hostname or "").endswith(".blob.core.windows.net") or url.query:
        raise ValueError("expected an unsigned Azure Blob HTTPS asset")
    container = url.path.split("/")[1]
    if not container:
        raise ValueError("missing storage container")
    return href + "?" + _container_token(url.hostname.split(".")[0], container)

def run(inventory_path, catalog_path, output, events):
    source = inventory_path.read_bytes()
    catalog = json.loads(catalog_path.read_bytes())
    if hashlib.sha256(source).hexdigest() != catalog["inventory_sha256"]:
        raise ValueError("catalog belongs to a different chip inventory")
    chips = {chip["chip_id"]: chip for chip in json.loads(source)["chips"]}
    output.mkdir(parents=True, exist_ok=True)
    results = {}
    for event in events:
        entry = catalog["events"][event]
        scene = entry["scenes"][0]
        grid = chips[entry["chip_id"]]["grid"]
        planes, sources = [], {}
        for band in ("vv", "vh"):
            try:
                values, sources[band] = aligned_raster(_sign(scene["assets"][band]), grid)
            except (OSError, RasterioError) as exc:
                raise RuntimeError(f"Earlier radar read failed for {event} {band} ({type(exc).__name__})") from None
            planes.append(values)
        stacked = np.stack(planes)
        common = np.isfinite(stacked).all(axis=0)
        stacked[:, ~common] = np.nan
        path = output / (entry["chip_id"] + ".tif")
        with rasterio.open(path, "w", count=2, dtype="float32", driver="GTiff",
                           width=grid["width"], height=grid["height"], crs=grid["crs"],
                           nodata=np.nan, transform=Affine(*grid["transform"]), compress="deflate") as dataset:
            dataset.write(stacked)
            dataset.descriptions = ("earlier_VV_source_units", "earlier_VH_source_units")
        results[event] = {
            "chip_id": entry["chip_id"], "scene": scene["item_id"], "source_datetime": scene["datetime"],
            "artifact": path.name, "artifact_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            "common_valid_pixels": int(common.sum()), "total_pixels": int(common.size),
            "source_bands": sources, "confirmed_pre_onset": False,
        }
        print(json.dumps({"event": "earlier_radar.window", "flood_event": event,
                          "common_valid_pixels": int(common.sum())}), flush=True)
    (output / "probe.json").write_text(json.dumps(results, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("inventory", "catalog", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--events", nargs="+", required=True)
    args = parser.parse_args()
    run(args.inventory, args.catalog, args.output, args.events)


if __name__ == "__main__":
    main()
