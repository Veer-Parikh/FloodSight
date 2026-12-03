# FloodSight assistant instructions

## Start here

1. Read [current state](memory/CURRENT_STATE.md) and the newest dated entry in [changelog](memory/changelog/).
2. Read the active [phase plan](docs/plans/README.md), the [BRD](docs/requirements/brd.md), and applicable [decisions](docs/decisions/README.md).
3. Use the [architecture](docs/architecture/overview.md) to locate the component and the [data contracts](docs/architecture/data-contracts.md) to check its boundaries.

## Working rules

- Keep raw data immutable. Track release, checksums, event membership and derived-label provenance.
- Split by flood event for primary evaluation. Fit thresholds, normalizers and hyperparameters without access to the outer test event. Keep random-chip results labeled as a diagnostic.
- Preserve spatial alignment and ignore ambiguous or invalid pixels consistently in loss, metrics and area reports.
- Develop with seeded synthetic fixtures and offline default tests. Require explicit opt-in for GPU jobs or dataset access.
- Keep training, evaluation and the read-only demo separate. Link reported results to a run manifest.
- Preserve a single guidance source here. Assistant-specific files only point to this file.

## Handoff

For every change, append a timestamped entry to the dated changelog. Refresh current state when status or blockers change. Mark completed phase tasks with evidence. Record durable architectural or methodological decisions as ADRs and systematic checks as dated audits.
