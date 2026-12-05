# Reproduce CPU flood precision experiments

Run from the FloodSight root. The raw input files come from the listed public Sen1Floods11 v1.1 manifests. Fetching is an explicit network operation. All evaluation and training containers below use the network-disabled Compose profiles.

```powershell
$env:PYTHONPATH = 'src'
python -m floodsight.data.acquire --raw-root data/raw --objects config/precision-objects.json
python -m floodsight.data.acquire --raw-root data/raw --objects config/precision-confirm-objects.json
docker compose build phase3 contextual

$study = '/output/phase3-study-20261203T104923Z-8b4bc398'
$development = @('/config/phase3-subset.json', '/config/confirmation-subset.json', '/config/calibration-subset.json', '/config/sampling-subset.json', '/config/hybrid-subset.json')
$mounts = @('--volume', "${PWD}/data/raw:/raw:ro", '--volume', "${PWD}/config:/config:ro", '--volume', "${PWD}/reports/generated:/output")

docker compose run --rm -T @mounts phase3 python -m floodsight.evaluation.precision_study --raw-root /raw --study $study --subset /config/precision-subset.json --output /output --prior $development[1] $development[2] $development[3] $development[4]

docker compose run --rm -T @mounts contextual python -m floodsight.evaluation.contextual_study --raw-root /raw --output /output --development @development --test /config/precision-subset.json

docker compose run --rm -T @mounts phase3 python -m floodsight.evaluation.retrain --raw-root /raw --output /output --development @development --test /config/precision-subset.json --config /config/phase3-cpu.json

$contextual = '/output/contextual-20261205T044549Z-c538b0b6'
docker compose run --rm -T @mounts contextual python -m floodsight.evaluation.precision_confirmation --raw-root /raw --output /output --contextual $contextual --study $study --subset /config/precision-confirm-subset.json
```

The Phase 3 study and the five development subsets must already be present. Use the corresponding [Phase 3 runbook](phase3-study.md) and the `*-objects.json` manifests if rebuilding from a clean workspace. Replace run paths with the IDs emitted by your reproduction. Checkpoints and inventories under `reports/generated/` are local. Load only the trained joblib files from your own verified workspace. Keep the 39 confirmation chips out of training and threshold selection.

For the focal U-Net's independent check, acquire `config/precision-focal-objects.json` and use the completed focal and contextual run IDs.

```powershell
$focal = '/output/retrain-20261205T044919Z-d785a647'
docker compose run --rm -T @mounts --volume "${PWD}/reports:/reports:ro" contextual python -m floodsight.evaluation.focal_confirmation --raw-root /raw --output /output --retrain $focal --contextual $contextual --study $study --subset /config/precision-focal-subset.json --prior-confirmation /reports/precision-confirm-run.json
```

The precision chart is reproduced with `python experiments/plot_precision.py` and Matplotlib 3.10.8. Input aggregate manifests are included in `reports/`.
