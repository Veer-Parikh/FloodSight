# Architecture

Use one Python package. Docker provides a CPU foundation and a deterministic test entry point. Add and pin data and ML dependencies when their phases begin. GPU training and the hosted demo will have separate entry points and runtime dependencies as they land.

| Path | Responsibility | Phase |
| --- | --- | --- |
| `src/floodsight/` | Smoke entry point and JSON logging | 0 |
| `src/floodsight/data/` | Acquisition, raster alignment, masks and splits | 1 |
| `src/floodsight/nn_scratch/` | NumPy exercises with PyTorch parity tests | 1 |
| `src/floodsight/baselines/` | Training-only threshold calibration and predictions | 1 |
| `src/floodsight/models/`, `training/` within the package | U-Net, masked loss and training runner | 2 |
| `src/floodsight/evaluation/` | Metrics, holdouts, overlays and area estimates | 2–3 |
| `app/` | Read saved predictions and metadata for the demo | 3 |
| `config/`, `experiments/` | Versioned run settings and experiment recipes | 1–3 |
| `data/`, `artifacts/`, `reports/` | Local data, model lineage and evaluation evidence | 1–3 |
| `infra/`, `tests/` | Runtime definitions and verification | 0–3 |

The data path is raw rasters → validated chip manifest and masks → versioned split → train and predict → reports and demo artifacts. See the [data contracts](data-contracts.md).
