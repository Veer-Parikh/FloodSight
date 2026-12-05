# Reproduce the CPU optimization experiments

Generate the original Phase 3 study and class-balanced confirmation checkpoints using the [study runbook](phase3-study.md) and [confirmation runbook](confirmation-cpu.md). Then run from the repo root:

```powershell
$env:PYTHONPATH = 'src'
python -m floodsight.data.acquire --raw-root data/raw --objects config/calibration-objects.json
python -m floodsight.data.acquire --raw-root data/raw --objects config/sampling-objects.json
docker compose run --build --rm phase3

$study = 'phase3-study-20261203T104923Z-8b4bc398'
$confirmation = 'confirmation-20261203T110955Z-ec5c0938'
docker compose run --rm -T --volume "${PWD}/data/raw:/input:ro" --volume "${PWD}/config:/config:ro" --volume "${PWD}/reports/generated:/output" phase3 python -m floodsight.evaluation.calibration_study --raw-root /input --study "/output/$study" --confirmation "/output/$confirmation" --subset /config/calibration-subset.json --output /output

docker compose run --rm -T --volume "${PWD}/data/raw:/input:ro" --volume "${PWD}/config:/config:ro" --volume "${PWD}/reports/generated:/output" phase3 python -m floodsight.evaluation.sampling_study --raw-root /input --study "/output/$study" --subset /config/sampling-subset.json --exclude /config/confirmation-subset.json /config/calibration-subset.json --output /output
```

Replace the run IDs with the IDs of your local replayed inputs if needed. The evaluation containers have networking disabled. Rare-tile folds run in four single-thread CPU workers by default. Pass `--workers 1` to reduce concurrent memory use. Keep raw chips and checkpoints local. Each run writes a manifest and one verified inventory per test event.

Use Matplotlib 3.10.8 with `python experiments/plot_calibration.py reports/calibration-run.json reports/calibration-area.png` to regenerate the sensitivity chart.

See [validation calibration and area semantics](../decisions/0009-validation-calibration-area.md) and the [rare-tile protocol](../decisions/0010-rare-tile-sampling.md).

## Export a review mask

Use the calibration run ID printed by the experiment. The exporter replays the frozen control and checks retained counts before writing. The three GeoTIFF bands are control prediction, proxy label and review required. Band 3 uses 1 for deferred pixels, 0 for retained pixels and 255 outside the evaluated footprint. Real rasters remain local.

```powershell
$calibration = 'calibration-20261203T112319Z-5bf20c58'
docker compose run --rm -T --volume "${PWD}/data/raw:/input:ro" --volume "${PWD}/reports/generated:/output" phase3 python -m floodsight.evaluation.export_review --study "/output/$study" --calibration "/output/$calibration" --raw-root /input --output "/output/$calibration/review"
```

## Protected flood comparison

Generate the rare-tile checkpoints before running this comparison.

```powershell
$sampled = 'sampling-20261203T112959Z-0ea93a3d'
python -m floodsight.data.acquire --raw-root data/raw --objects config/hybrid-objects.json
docker compose run --rm -T --volume "${PWD}/data/raw:/input:ro" --volume "${PWD}/config:/config:ro" --volume "${PWD}/reports/generated:/output" phase3 python -m floodsight.evaluation.hybrid_study --raw-root /input --study "/output/$study" --sampled "/output/$sampled" --subset /config/hybrid-subset.json --exclude /config/confirmation-subset.json /config/calibration-subset.json /config/sampling-subset.json --output /output
```
