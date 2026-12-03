# Development guide

## Testing

Run `docker compose run --build --rm tests` or the host command in the [first-run runbook](../runbooks/first-run.md). Keep test discovery under `tests/`. Use tiny generated fixtures by default. Put download, GPU and large-data checks behind explicit opt-in when those capabilities land. Cover failures at component boundaries, including invalid masks, grids and split leakage.

## Logging

Initialize logging at the entry point. Use module loggers named under `floodsight` and stable event names. JSON lines go to stdout with UTC timestamp, level, logger and event fields. Log exceptions at the boundary that handles them. As pipeline phases land, add structured run ID, stage, durations and counts to the formatter and test field serialization. Keep credentials and raw payloads out of logs.

## Experiment tracking

Keep configuration and experiment recipes under version control. Store generated outputs locally by run ID and publish selected report files when their provenance is recorded. Use the [run manifest contract](../architecture/data-contracts.md) even if an external experiment tracker is added.

## Phase 1 parity checks

Run `docker compose run --build --rm phase1-tests`. The separate Linux CPU image installs NumPy and PyTorch during build. The test container runs offline with read-only source and test mounts. Exercise inputs use NCHW layout and OIHW convolution weights.
