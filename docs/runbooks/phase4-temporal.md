# Reproduce the earlier radar and temporal pilots

Use the original Phase 3 generated inventory. The catalog stage requests public metadata. The two raster commands deliberately run a network-enabled container to read bounded cloud windows. Model evaluation still uses the offline Compose profiles.

```powershell
$study = 'phase3-study-20261203T104923Z-8b4bc398'
$env:PYTHONPATH = 'src'
python -m floodsight.data.pre_event --inventory "reports/generated/$study/inventory.json" --output reports/phase4-catalog.json

docker compose build phase3
docker run --rm --mount "type=bind,source=${PWD}/src,target=/workspace/src,readonly" --mount "type=bind,source=${PWD}/reports,target=/reports" floodsight-phase3 python -m floodsight.data.radar_probe --inventory "/reports/generated/$study/inventory.json" --catalog /reports/phase4-catalog.json --output /reports/generated/phase4-radar-all --events Bolivia Ghana India Mekong Nigeria Pakistan Paraguay Somalia Spain Sri-Lanka USA

docker run --rm --mount "type=bind,source=${PWD}/src,target=/workspace/src,readonly" --mount "type=bind,source=${PWD}/config,target=/config,readonly" --mount "type=bind,source=${PWD}/reports,target=/reports" floodsight-phase3 python -m floodsight.data.temporal_pilot --inventory "/reports/generated/$study/inventory.json" --catalog /reports/phase4-catalog.json --chronology /config/phase4-spain-chronology.json --output /reports/generated/phase4-spain-temporal
```

The temporal output contains median VV, median VH and the count of paired valid earlier observations. Use the declared source units. Read [the chronology and radiometric decision](../decisions/0012-independent-radar-history.md) before using the output as a model input.

## Matched radar experiment

```powershell
docker compose build phase3 contextual
docker run --rm --mount "type=bind,source=${PWD}/src,target=/workspace/src,readonly" --mount "type=bind,source=${PWD}/data/raw,target=/raw,readonly" --mount "type=bind,source=${PWD}/config,target=/config,readonly" --mount "type=bind,source=${PWD}/reports,target=/reports" floodsight-phase3 python -m floodsight.data.temporal_pair --raw-root /raw --development /config/phase3-subset.json --test /config/precision-subset.json --catalog /reports/phase4-catalog.json --chronologies /config/phase4-chronologies.json --output /reports/generated/phase4-pairs
docker compose run --rm -T --volume "${PWD}/data/raw:/raw:ro" --volume "${PWD}/reports/generated:/output" contextual python -m floodsight.evaluation.contextual_study --raw-root /raw --output /output --pairs /output/phase4-pairs
```

The acquisition writes the observed VV and VH, earlier median VV and VH, change in dB, and the valid-count band. In the comparison the two models share the current radar, optical bands and pixel validity. Only the temporal candidate gets the earlier median and change features. To reproduce the follow-up on new chips, substitute `/config/precision-confirm-subset.json`, `/config/phase4-chronologies-expanded.json` and the output directory `phase4-pairs-confirm`.

## Review the matched pixel decisions

```powershell
$mounts = @('--volume', "${PWD}/data/raw:/raw:ro", '--volume', "${PWD}/reports/generated:/output")
$paired = '/output/phase4-pairs-confirm'
docker compose run --rm -T @mounts contextual python -m floodsight.evaluation.temporal_review --raw-root /raw --pairs $paired --study /output/contextual-20261205T045701Z-8c10e3b3 --chip Nigeria_600295 --output /output/history-review-confirm
```

The result contains the single-date class, radar-history class, change code, and reference. The JSON records class changes and their WGS84 area in km² within the common evaluation footprint. Load the GeoTIFF locally. Use the manifest's change-code legend. Real-chip imagery and predictions are local.

## Fit the reference model and map an aligned chip

```powershell
docker compose run --rm -T @mounts contextual python -m floodsight.training.temporal_model --raw-root /raw --pairs $paired --output /output/temporal-reference-release

$release = '/output/temporal-reference-release'
$optical = '/raw/v1.1/data/flood_events/HandLabeled/S2Hand/Nigeria_600295_S2Hand.tif'
docker compose run --rm -T @mounts contextual python -m floodsight.models.temporal_raster --release "$release/release.json" --rtc "$paired/Nigeria_600295.tif" --optical $optical --output "$release/Nigeria_600295-prediction.tif"
```

Use matching RTC platform, instrument mode and orbit with at least two valid days before the documented event cutoff. The optical raster must use the 13-band Sen1Floods11 order. This command accepts imagery without labels. It writes class 255 wherever input coverage is unsupported. Use a new output path for repeat runs.

## Cross-platform evaluation

For the additional experiment, run acquisition with `--allow-cross-platform-history --reuse /reports/generated/phase4-pairs-confirm --output /reports/generated/phase4-pairs-cross`. The command still requires the same orbit and instrument mode. It prefers two or more earlier observations from the current platform and records the historical platform when it uses the alternate platform. Run the same offline contextual comparison against that directory. The [evaluation report](../../reports/precision-results.md) gives the preliminary coverage and cautions.

Repeat the evaluation on the later 36-chip reserve by replacing the test subset with `/config/precision-focal-subset.json`, using `--reuse /reports/generated/phase4-pairs-cross`, and writing to `/reports/generated/phase4-pairs-independent`. Score the existing event-fold models without retraining.

```powershell
docker compose run --rm -T @mounts contextual python -m floodsight.evaluation.temporal_confirmation --raw-root /raw --pairs /output/phase4-pairs-independent --temporal /output/contextual-20261205T050156Z-d77c54ff --study /output/phase3-study-20261203T104923Z-8b4bc398 --output /output/phase4-independent-run.json
```

## CPU model improvement experiments

The CPU challenger combines development pairs from the wider nine-event study and the original pilot. It withholds the final paired reserve and uses two separate inner validation events per fold. Use the existing pinned local products and acquisition manifests from this runbook.

```powershell
$mounts = @('--volume', "${PWD}/data/raw:/raw:ro", '--volume', "${PWD}/reports:/reports")
docker compose run --rm -T @mounts contextual python -m floodsight.evaluation.temporal_challenger_study --raw-root /raw --pairs /reports/generated/phase4-pairs-independent --baseline /reports/phase4-independent-run.json --output /reports/generated --development /reports/generated/phase4-pairs-cross /reports/generated/phase4-pairs

docker compose run --rm -T @mounts contextual python -m floodsight.evaluation.temporal_fusion --raw-root /raw --pairs /reports/generated/phase4-pairs-independent --baseline /reports/phase4-independent-run.json --temporal /reports/generated/contextual-20261205T050156Z-d77c54ff --single-date /reports/generated/fallback-20261205T091335Z-d3b21963 --output /reports/generated/temporal-fusion-run.json
```

Replace the generated run paths if you reproduce the earlier runs. The [CPU improvement plan](../plans/temporal-cpu-improvement.md) documents the comparison and selection rules.

Export the fixed equal-weight combination with the same fold checkpoints. This accepts aligned products without any label files and writes class 255 where the prediction cannot be evaluated from both inputs.

```powershell
$mounts = @('--volume', "${PWD}/data/raw:/raw:ro", '--volume', "${PWD}/reports/generated:/output")
$raw = '/raw/v1.1/data/flood_events/HandLabeled'
$chip = 'Pakistan_1036366'
docker compose run --rm -T @mounts contextual python -m floodsight.models.fusion_raster --rtc "/output/phase4-pairs-independent/$chip.tif" --radar "$raw/S1Hand/${chip}_S1Hand.tif" --optical "$raw/S2Hand/${chip}_S2Hand.tif" --temporal /output/contextual-20261205T050156Z-d77c54ff/run.json --single-date /output/fallback-20261205T091335Z-d3b21963/run.json --fold Pakistan --output "/output/fusion-export/${chip}-prediction.tif"
```

Use a new output path for repeat runs. The GeoTIFF sidecar records the exact model checkpoints and input products. See the [matched results](../../reports/temporal-cpu-improvement.md).

Fit the optional score adjustment on the validation events shared by both frozen component models. The final reserve remains excluded from this choice.

```powershell
$mounts = @('--volume', "${PWD}/data/raw:/raw:ro", '--volume', "${PWD}/reports:/reports")
docker compose run --rm -T @mounts contextual python -m floodsight.evaluation.fusion_calibration --raw-root /raw --pairs /reports/generated/phase4-pairs-independent --calibration /reports/generated/phase4-pairs-cross --fusion /reports/temporal-fusion-run.json --temporal /reports/generated/contextual-20261205T050156Z-d77c54ff --single-date /reports/generated/fallback-20261205T091335Z-d3b21963 --output /reports/generated/fusion-calibration-run.json
```

Check spatial coverage on the same acquisitions after the CPU challenger has finished. The command verifies checkpoint hashes and replays the original window counts before reporting the remaining pixels. The reserve chip IDs and outer evaluation events stay the same.

```powershell
$mounts = @('--volume', "${PWD}/data/raw:/raw:ro", '--volume', "${PWD}/reports:/reports")
docker compose run --rm -T @mounts contextual python -m floodsight.evaluation.temporal_spatial --raw-root /raw --pairs /reports/generated/phase4-pairs-independent --fusion /reports/temporal-fusion-run.json --temporal /reports/generated/contextual-20261205T050156Z-d77c54ff --single-date /reports/generated/fallback-20261205T091335Z-d3b21963 --challenger /reports/generated/temporal-challenger-20261208T101228Z-9ddb61c3 --output /reports/generated/temporal-spatial-run.json
```

Use the generated challenger directory from your own run when repeating training. The manifest separates the original windows from the remaining pixels and includes an event breakdown for each model.
