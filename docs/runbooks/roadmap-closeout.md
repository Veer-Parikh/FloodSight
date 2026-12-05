# Verify and reproduce the roadmap closeout

## Offline verification

Run the complete Docker suite from a clean checkout with Docker in Linux mode and a host Python installation.

```powershell
python infra/verify.py
```

Image builds resolve pinned dependencies when necessary. The smoke and test containers run with networking disabled and without data or model mounts.

## Matched threshold and U-Net comparison

Reproduce the Phase 3 study from the [Phase 3 runbook](phase3-study.md). Use its generated study directory in the command below. The source checkpoints and pinned Sen1Floods11 inputs must already be available locally.

```powershell
$study = '/output/phase3-study-20261203T104923Z-8b4bc398'
$mounts = @('--volume', "${PWD}/data/raw:/raw:ro", '--volume', "${PWD}/reports/generated:/output")
docker compose run --rm -T @mounts phase3 python -m floodsight.evaluation.roadmap_benchmark --raw-root /raw --study $study --output /output
```

The runner fits both thresholds and reconstructs the radar-only and optical-only seen-event checkpoints from the original partitions. Read the [reported scores and limitations](../../reports/roadmap-benchmark.md) and the [fold manifest](../../reports/roadmap-benchmark-run.json).

## External-event validation

The [external evaluation adapter](external-holdout.md) takes local, independent reference masks and frozen predictions. The current benchmark results cover the Sen1Floods11 event collection.

## Single-date fallback

Run this when compatible radar and optical imagery is present for the current scene and earlier radar is unavailable. The evaluation checkpoints use geographic holdouts. Use the fold named after the held-out event to reproduce that event's map. The runs below require the pinned local chips referenced by the eight configuration subsets.

```powershell
$mounts = @('--volume', "${PWD}/data/raw:/raw:ro", '--volume', "${PWD}/config:/config:ro", '--volume', "${PWD}/reports:/reports")
$development = @('/config/phase3-subset.json', '/config/confirmation-subset.json', '/config/calibration-subset.json', '/config/sampling-subset.json', '/config/hybrid-subset.json', '/config/precision-subset.json', '/config/precision-confirm-subset.json')
docker compose run --rm -T -e OMP_NUM_THREADS=3 @mounts contextual python -m floodsight.evaluation.fallback_study --raw-root /raw --test /config/precision-focal-subset.json --baseline /reports/focal-confirm-run.json --output /reports/generated --development @development

$run = '/reports/generated/fallback-20261205T091335Z-d3b21963/run.json'
$raw = '/raw/v1.1/data/flood_events/HandLabeled'
$chip = 'Pakistan_1036366'
docker compose run --rm -T @mounts contextual python -m floodsight.models.fallback_raster --study $run --fold Pakistan --radar "$raw/S1Hand/${chip}_S1Hand.tif" --optical "$raw/S2Hand/${chip}_S2Hand.tif" --output "/reports/generated/fallback-export/${chip}-prediction.tif"
```

Use a different output filename on repeat runs. Input rasters share a grid and use the original Sen1Floods11 band ordering. The radar uses VV and VH in dB. The label-free inference command exports the map and a JSON sidecar with input hashes, checkpoint hash, split provenance and valid-pixel counts. See the [fallback report](../../reports/roadmap-fallback.md) for the held-out results.
