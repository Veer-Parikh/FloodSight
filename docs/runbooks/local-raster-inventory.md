# Local raster inventory

Prepare a JSON specification that lists products already available on disk. Paths in each chip are relative to the raw root. The bands list declares band order according to source metadata. The validator checks band counts.

```json
{
  "release": "fixture-v1",
  "bands": {"radar": ["VV", "VH"], "water": ["water"]},
  "chips": [
    {
      "chip_id": "chip-001",
      "event_id": "event-001",
      "products": {"radar": "radar.tif", "water": "water.tif"}
    }
  ]
}
```

Run from the project root after placing the specification at `config/inventory.local.json` and the local files under `data/raw/`.

```powershell
docker compose run --build --rm -T --volume "${PWD}/data/raw:/input:ro" --volume "${PWD}/config:/config:ro" phase1-tests python -m floodsight.data.inventory --raw-root /input --spec /config/inventory.local.json
```

The command prints a JSON manifest on success and reports errors on stderr. Capture stdout after a successful run to persist it outside the raw tree. Products must share CRS and dimensions. Their affine grids must agree within one millionth of a pixel at every corner. The manifest records SHA-256 of the GeoTIFF bytes and counts pixels valid in every band using internal masks, nodata and finite-value checks. Event IDs and semantic band order come from the specification. The command uses CPU and reads local files only.

## Event split

Call `floodsight.data.splits.event_split(manifest, events_by_fold)` with explicit event lists keyed by `train`, `validation` and `test`. The result includes canonical inventory and split SHA-256 digests. Every inventory event must be assigned once and every fold must be populated. Pass this split manifest to future baseline and training runners so they use the same chip assignments.
