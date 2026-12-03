# FloodSight

FloodSight is a research project for mapping floodwater, permanent water, and land from satellite image chips and measuring how well a U-Net generalizes to unseen flood events.

## Run the foundation

From the project root with Docker Desktop set to Linux containers:

```powershell
docker compose run --build --rm smoke
docker compose run --build --rm tests
```

For the host alternative and expected output, see the [first-run guide](docs/runbooks/first-run.md).

## Project status

Start with [current state](memory/CURRENT_STATE.md), the [business requirements](docs/requirements/brd.md), and the [phase plans](docs/plans/README.md). Coding assistants use [AGENTS.md](AGENTS.md).

## Approach and baseline

Use Sen1Floods11 and compare radar VH and optical water-index thresholds with radar, optical and fused U-Nets. Evaluate with held-out flood events and use a random-chip split as a diagnostic.

## Results

| Deliverable | Status |
| --- | --- |
| Binary water threshold baselines | [Phase 1 CPU results](reports/phase1-baselines.md) |
| U-Net model metrics | [Phase 2 CPU results](reports/phase2-results.md) |
| Ablations and failure analysis | Planned |
| Overlay gallery and live demo | Planned |

The [generalization plan](docs/plans/phases/phase-3-generalization.md) defines the evidence needed to fill this table.
