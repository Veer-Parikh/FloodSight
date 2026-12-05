# Reproduce the fresh-chip CPU comparison

The Phase 3 study remains the historical baseline. Use its original generated inventory, manifest and checkpoints. Generate them by following the [Phase 3 runbook](phase3-study.md) if your workspace lacks the saved study.

From the project root:

```powershell
$env:PYTHONPATH = 'src'
python -m floodsight.data.acquire --raw-root data/raw --objects config/confirmation-objects.json
docker compose run --rm phase3
$study = 'phase3-study-20261203T104923Z-8b4bc398'
docker compose run --rm -T --volume "${PWD}/data/raw:/input:ro" --volume "${PWD}/config:/config:ro" --volume "${PWD}/reports/generated:/output" phase3 python -m floodsight.evaluation.confirmation --raw-root /input --study "/output/$study" --subset /config/confirmation-subset.json --output /output
```

The acquisition pins both fresh chips per event. Training and evaluation run in the network-disabled CPU image. Each event writes its verified fresh-chip inventory and candidate checkpoint. The final manifest records both confusion matrices and training-only class weights, selected epochs and checkpoint hashes. Keep the raw images and weights local.

The [experiment protocol](../decisions/0008-confirmation-recipe.md) defines the acceptance rule and the changes relative to the frozen control.
