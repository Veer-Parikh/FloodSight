"""Discover earlier, same-orbit Sentinel-1 RTC scenes before temporal modeling."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import date, datetime, timedelta
import hashlib
import json
from pathlib import Path
from urllib.parse import urlencode, urlsplit, urlunsplit
from urllib.request import urlopen


CATALOG = "https://planetarycomputer.microsoft.com/api/stac/v1"
COLLECTION = "sentinel-1-rtc"
EVENT_METADATA = "https://storage.googleapis.com/sen1floods11/v1.1/Sen1Floods11_Metadata.geojson"


def search_window(reference, onset=None):
    cutoff = reference - timedelta(days=30)
    if onset is not None:
        if onset > reference:
            raise ValueError("event onset cannot be after the reference acquisition")
        cutoff = min(cutoff, onset)
    return cutoff - timedelta(days=90), cutoff


def _inside_ring(x, y, ring):
    inside = False
    for (x1, y1), (x2, y2) in zip(ring, ring[1:]):
        if (y1 > y) != (y2 > y) and x < x1 + (x2 - x1) * (y - y1) / (y2 - y1):
            inside = not inside
    return inside


def _contains(geometry, bounds):
    west, south, east, north = bounds
    corners = [(west, south), (west, north), (east, south), (east, north),
               ((west+east)/2, (south+north)/2)]
    if geometry["type"] not in {"Polygon", "MultiPolygon"}:
        return False
    polygon = geometry["coordinates"]
    polygons = [polygon] if geometry["type"] == "Polygon" else polygon
    return any(
        all(_inside_ring(x, y, outer) and not any(_inside_ring(x, y, hole) for hole in holes)
            for x, y in corners)
        for outer, *holes in polygons
    )


def candidates(items, bounds, orbit_state, relative_orbit, start, cutoff):
    scenes = []
    for item in items:
        props = item["properties"]
        recorded = datetime.fromisoformat(props["datetime"]).date()
        if (props.get("sat:orbit_state") != orbit_state
                or props.get("sat:relative_orbit") != relative_orbit
                or not start <= recorded < cutoff
                or not set(("VV", "VH")) <= set(props.get("sar:polarizations", ()))
                or not _contains(item["geometry"], bounds)):
            continue
        assets = {}
        for band in ("vv", "vh"):
            asset = item.get("assets", {}).get(band)
            if asset is not None:
                url = urlsplit(asset["href"])
                assets[band] = urlunsplit((url.scheme, url.netloc, url.path, "", ""))
        if len(assets) == 2:
            scenes.append({"item_id": item["id"], "datetime": props["datetime"], "assets": assets})
    distinct = {scene["item_id"]: scene for scene in scenes}
    return sorted(distinct.values(), key=lambda row: (row["datetime"], row["item_id"]), reverse=True)


def _get(url):
    with urlopen(url, timeout=35) as handle:
        return handle.read()


def chip_bounds(grid):
    dx, b, west, d, dy, north = grid["transform"]
    if grid["crs"] != "EPSG:4326" or b or d or dx <= 0 or dy >= 0:
        raise ValueError("catalog queries require a north-up EPSG:4326 chip")
    return west, north + dy * grid["height"], west + dx * grid["width"], north


def search_items(bounds, state, orbit, start, cutoff):
    params = {"collections": COLLECTION, "limit": 100, "bbox": ",".join(map(str, bounds)),
              "datetime": f"{start}T00:00:00Z/{cutoff}T00:00:00Z",
              "query": json.dumps({"sat:orbit_state": {"eq": state}, "sat:relative_orbit": {"eq": orbit}})}
    url = f"{CATALOG}/search?{urlencode(params)}"
    items = []
    for _ in range(10):
        page = json.loads(_get(url))
        items.extend(page["features"])
        next_page = next((link["href"] for link in page.get("links", ())
                          if link["rel"] == "next"), None)
        if not next_page:
            break
        if not next_page.startswith(CATALOG + "/search?"):
            raise ValueError("unexpected STAC pagination URL")
        url = next_page
    else:
        raise ValueError("catalog result exceeded pagination budget")
    return items


def _event_search(chip, source):
    bounds = chip_bounds(chip["grid"])
    reference = date.fromisoformat(source["s1_date"].replace("/", "-"))
    start, cutoff = search_window(reference)
    state, orbit = source["orbit"].lower(), int(source["rel_orbit_num"])
    items = search_items(bounds, state, orbit, start, cutoff)
    return {
        "chip_id": chip["chip_id"], "radar_reference_date": str(reference),
        "window_start": str(start), "window_cutoff_exclusive": str(cutoff),
        "orbit_state": state, "relative_orbit": orbit, "bbox": bounds,
        "scenes": candidates(items, bounds, state, orbit, start, cutoff)[:5],
        "event_onset_independently_verified": False,
    }


def run(inventory_file, output):
    source_bytes = _get(EVENT_METADATA)
    events = {row["properties"]["location"]: row["properties"]
              for row in json.loads(source_bytes)["features"]}
    inventory_bytes = inventory_file.read_bytes()
    representative = {}
    for chip in sorted(json.loads(inventory_bytes)["chips"], key=lambda item: item["chip_id"]):
        representative.setdefault(chip["event_id"], chip)
    aliases = {"Mekong": "Cambodia"}
    with ThreadPoolExecutor(max_workers=6) as pool:
        tasks = {event: pool.submit(_event_search, chip, events[aliases.get(event, event)])
                 for event, chip in representative.items()}
        result = {name: task.result() for name, task in sorted(tasks.items())}
    output.parent.mkdir(parents=True, exist_ok=True)
    report = {
        "stac_collection": COLLECTION,
        "event_metadata_sha256": hashlib.sha256(source_bytes).hexdigest(),
        "inventory_sha256": hashlib.sha256(inventory_bytes).hexdigest(),
        "events": result,
    }
    output.write_text(json.dumps(report, sort_keys=True, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({name: len(row["scenes"]) for name, row in result.items()}))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for option in ("inventory", "output"):
        parser.add_argument("--" + option, type=Path, required=True)
    args = parser.parse_args()
    run(args.inventory, args.output)


if __name__ == "__main__":
    main()
