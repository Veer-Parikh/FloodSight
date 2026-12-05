# Reproduce the frozen CPU holdout

Use the Phase 1 inventory and split from the [Phase 1 CPU runbook](phase1-cpu.md), the matching Phase 2 run manifest and its local checkpoint directory. The [Phase 2 runbook](phase2-cpu.md) describes how to regenerate checkpoints. Use the manifest from the same training run as the checkpoint files.

From the project root:

```powershell
docker compose run --build --rm phase3
$phase1 = 'phase1-20261203T070806Z-d1497062'
$phase2 = 'phase2-20261203T071818Z-1d9a8863'
docker compose run --rm -T --volume "${PWD}/data/raw:/input:ro" --volume "${PWD}/reports:/reports:ro" --volume "${PWD}/reports/generated:/output" phase3 python -m floodsight.evaluation.holdout --raw-root /input --inventory "/output/$phase1/inventory.json" --split "/output/$phase1/split.json" --phase2 /reports/phase2-run.json --checkpoints "/output/$phase2" --output /output
```

Each completed run writes `run.json` and one two-band GeoTIFF per chip and modality under `reports/generated/<run-id>/`. Band 1 is the predicted class. Band 2 is the proxy target. Both bands use 255 for ignored or deduplicated pixels. Keep the rasters local under the source terms.

The runner loads only the frozen test fold. It restores Phase 2 normalization and checkpoints and performs neither optimization nor augmentation. Per-event totals are computed from pooled confusion counts and unique valid area. See the [evaluation decision](../decisions/0006-phase3-frozen-holdout.md) for the scope of the initial comparison.
