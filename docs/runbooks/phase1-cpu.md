# Reproduce the Phase 1 CPU run

Run from the project root. The raw data acquisition step uses the public Google Cloud Storage JSON API and the [pinned object list](../../config/phase1-objects.json). The [subset configuration](../../config/phase1-subset.json) records the chip IDs and event assignments.

```powershell
$env:PYTHONPATH = 'src'
python -m floodsight.data.acquire --raw-root data/raw --objects config/phase1-objects.json
New-Item -ItemType Directory -Force reports/generated | Out-Null
docker compose run --build --rm -T --volume "${PWD}/data/raw:/input:ro" --volume "${PWD}/config:/config:ro" --volume "${PWD}/reports/generated:/output" phase1-tests python -m floodsight.baselines.phase1 --raw-root /input --spec /config/phase1-subset.json --output /output
docker compose run --rm phase1-tests
```

Acquisition requires network permission and uses about 47 MB. Repeated acquisition verifies existing bytes and preserves the raw files. The experiment container has networking disabled. Each run prints its ID and writes the inventory, event split, run metrics and raster gallery beneath `reports/generated/<run-id>/`. Use the [exploration notebook](../../notebooks/phase1-chip-exploration.ipynb) to inspect the local gallery.
