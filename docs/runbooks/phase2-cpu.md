# Reproduce the Phase 2 CPU experiments

Run the [Phase 1 procedure](phase1-cpu.md) first to generate `inventory.json` and `split.json`. Use the same frozen split and find the new Phase 1 run ID in the command output.

Download the official TorchVision ResNet-18 weights into the ignored local artifacts folder. The training runner checks their full SHA-256 against [the CPU configuration](../../config/phase2-cpu.json). It opens only training and validation rasters and validates each object hash before reading pixels.

```powershell
New-Item -ItemType Directory -Force artifacts/pretrained | Out-Null
curl.exe --fail --location --output artifacts/pretrained/resnet18-f37072fd.pth https://download.pytorch.org/models/resnet18-f37072fd.pth
docker compose run --build --rm phase2

$phase1 = 'phase1-20261203T070806Z-d1497062'  # Use the run ID from your Phase 1 output.
docker compose run --rm -T --volume "${PWD}/data/raw:/input:ro" --volume "${PWD}/config:/config:ro" --volume "${PWD}/artifacts:/artifacts:ro" --volume "${PWD}/reports/generated:/output" phase2 python -m floodsight.training.phase2 --raw-root /input --inventory "/output/$phase1/inventory.json" --split "/output/$phase1/split.json" --config /config/phase2-cpu.json --weights /artifacts/pretrained/resnet18-f37072fd.pth --output /output --base-commit (git rev-parse HEAD)
```

The experiment runs with networking disabled. Each run writes a local manifest, per-variant metrics and eleven checkpoints beneath `reports/generated/<run-id>/`. The manifest records exact source hashes, checkpoint names and checkpoint SHA-256 values. The runner reloads every selected checkpoint and verifies its validation metrics before completing the run. Raw input, pretrained weights and trained checkpoints stay local.

To regenerate the curves, use `python experiments/plot_phase2.py reports/phase2-run.json reports/phase2-learning-curves.png` with Matplotlib 3.10.8 installed.
