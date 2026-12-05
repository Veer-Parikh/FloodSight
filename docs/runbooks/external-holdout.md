# Evaluate on an independent event collection

The scorer accepts local aligned masks and frozen model manifests. Choose the external events, reference source, exclusions and comparison policy before scoring. Check acquisition dates and flood extents against the original event list and record any aliases or overlaps. The command rejects known event IDs and training or validation IDs. Reviewing aliases, dates and overlapping flood extents requires the source records.

Kuro Siwo is a candidate for manual three-class labels on additional events. It provides earlier Sentinel-1 observations. The current FloodSight radar-history model also needs co-registered Sentinel-2 optical inputs, so evaluate compatible event scenes only after checking their acquisition dates and units. Fetching a new dataset requires explicit opt-in. [Kuro Siwo paper](https://papers.nips.cc/paper/2024/hash/43612b0662cb6a4986edf859fd6ebafe-Abstract-Datasets_and_Benchmarks_Track.html) · [FloodSight input contracts](../architecture/data-contracts.md)

Convert the reference masks and each frozen method's output to a shared, north-up EPSG:4326 grid. Use nearest-neighbor resampling when projecting class labels. Use 0 for land, 1 for permanent water, 2 for event floodwater and 255 for ignored or unavailable pixels. Keep the original labels immutable. Document any class-code conversion and include the sources, product versions and event-selection rationale alongside the specification.

Example `external-spec.json` for two methods:

```json
{
  "release": "independent-label-release-id",
  "bands": {
    "reference": ["class"],
    "radar_history": ["class"],
    "single_date": ["class"]
  },
  "chips": [
    {
      "event_id": "external-event-01",
      "chip_id": "external-chip-01",
      "products": {
        "reference": "labels/chip-01.tif",
        "radar_history": "predictions/temporal/chip-01.tif",
        "single_date": "predictions/single-date/chip-01.tif"
      }
    }
  ]
}
```

Model release manifests declare `training_events`, optionally `validation_events`, and `checkpoint_sha256`. Record them when saving the predictions. Use the prior [radar-history runbook](phase4-temporal.md) to generate label-free maps from compatible imagery. Set the mount paths to your local prepared data and manifests.

```powershell
$external = 'data/processed/external'
docker compose run --rm -T --volume "${PWD}/${external}:/external:ro" --volume "${PWD}/config:/config:ro" --volume "${PWD}/reports/generated:/output" phase3 python -m floodsight.evaluation.external_holdout --raw-root /external --spec /external/external-spec.json --known-subset /config/phase3-subset.json --model radar_history /external/releases/temporal.json --model single_date /external/releases/single-date.json --output /output/external-evaluation
```

The result reports each event's unique labeled footprint and shared prediction footprint, with confusion counts, per-class scores and pixel coverage. Retain that coverage when comparing model accuracy. The synthetic fixture verifies the scorer. A real independent-event result requires compatible imagery and references.
