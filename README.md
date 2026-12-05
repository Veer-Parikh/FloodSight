# FloodSight

FloodSight is a research project for mapping floodwater, permanent water, and land from satellite image chips and measuring how well a U-Net generalizes to unseen flood events.

## Run the foundation

From the project root with Docker Desktop set to Linux containers:

```powershell
docker compose run --build --rm smoke
docker compose run --build --rm tests
```

For all offline CPU checks, run `python infra/verify.py`. See the [first-run guide](docs/runbooks/first-run.md) for the host smoke test.

## Project status

Start with [current state](memory/CURRENT_STATE.md), the [business requirements](docs/requirements/brd.md), and the [phase plans](docs/plans/README.md). Coding assistants use [AGENTS.md](AGENTS.md).

## Approach and baseline

Use Sen1Floods11 and compare radar VH and optical water-index thresholds with radar, optical and fused U-Nets. Evaluate with held-out flood events and use a random-chip split as a diagnostic.

## Results

| Deliverable | Status |
| --- | --- |
| Binary water threshold baselines | [Phase 1 CPU results](reports/phase1-baselines.md) |
| U-Net model metrics | [Phase 2 CPU results](reports/phase2-results.md) |
| Initial Bolivia event holdout | [Phase 3 CPU results](reports/phase3-bolivia-holdout.md) |
| Ablations and failure analysis | [Phase 3 study](reports/phase3-results.md) and [Why my flood model failed on a new country](docs/guides/why-flood-model-failed.md) |
| Matched thresholds and U-Nets | [Seen-event and held-out results](reports/roadmap-benchmark.md) |
| Radar-history model | [Controlled results and confirmation](reports/precision-results.md) |
| Overlay gallery and live demo | [Local viewer](docs/runbooks/phase3-study.md) and [public Space](https://huggingface.co/spaces/veer-parikh/FloodSight) |

The [Phase 3 runbook](docs/runbooks/phase3-study.md) reproduces the event comparison and local viewer.

The [fresh-chip comparison](reports/confirmation-results.md) records the effect of a longer class-balanced recipe against the frozen Phase 3 reference.

[Optimization results](reports/optimization-results.md) and the [interview walkthrough](docs/guides/floodsight-interview.md) explain the flood review output and the model trade-offs.

[Phase 4 temporal pilot](reports/phase4-temporal-pilot.md) tests independent earlier radar history for separating permanent water from current inundation.

The [CPU precision runbook](docs/runbooks/precision-recovery.md) reproduces fresh-chip comparisons and the larger spatial models.

The [single-date fallback](reports/roadmap-fallback.md) covers compatible imagery without pre-event radar. The [roadmap verification guide](docs/runbooks/roadmap-closeout.md) reproduces the final comparisons and offline checks.
