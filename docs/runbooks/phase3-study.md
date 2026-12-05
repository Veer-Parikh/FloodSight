# Reproduce the full CPU event study

From the project root, fetch the [pinned expansion objects](../../config/phase3-objects.json) and run the network-disabled evaluation container. The full subset is approximately 130 MB.

```powershell
$env:PYTHONPATH = 'src'
python -m floodsight.data.acquire --raw-root data/raw --objects config/phase3-objects.json
docker compose run --build --rm phase3
docker compose run --rm -T --volume "${PWD}/data/raw:/input:ro" --volume "${PWD}/config:/config:ro" --volume "${PWD}/reports/generated:/output" phase3 python -m floodsight.evaluation.study --raw-root /input --subset /config/phase3-subset.json --config /config/phase3-cpu.json --output /output
```

The command writes a completed manifest after all folds finish. Fold subdirectories retain the local checkpoints and test metrics. Each reported metric traces to an event or diagnostic fold, the best validation epoch and the corresponding checkpoint digest.

## Real-chip viewer

Generate the ten case previews after a completed run. Replace the study ID with the ID printed by the run.

```powershell
$study = 'phase3-study-20261203T104923Z-8b4bc398'
docker compose run --rm -T --volume "${PWD}/reports/generated:/output" phase3 python -m floodsight.evaluation.study_area "/output/$study"
docker compose run --rm -T --volume "${PWD}/data/raw:/input:ro" --volume "${PWD}/reports/generated:/output" phase3 python -m floodsight.evaluation.gallery --study "/output/$study" --raw-root /input
python -m venv .venv
& .venv/Scripts/python.exe -m pip install -r app/requirements.txt
& .venv/Scripts/python.exe app/viewer.py "reports/generated/$study/gallery"
```

The viewer listens on loopback and reads only saved case previews. It reports a missing manifest or preview before launching. Footprint and area refer to the sampled windows on this chip. Do not upload the real previews to the public Space.

## Hosted viewer

The [public Space](https://huggingface.co/spaces/veer-parikh/FloodSight) serves the synthetic demo from `app/space/`. Publish only that directory and check the Space card records a static SDK. Public examples are illustrative and need no model checkpoint.

To regenerate the event chart, use `python experiments/plot_phase3.py reports/phase3-study-run.json reports/phase3-event-comparison.png` with Matplotlib 3.10.8.
