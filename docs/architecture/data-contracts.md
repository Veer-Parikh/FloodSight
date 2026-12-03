# Planned data contracts

- **Dataset manifest** records release, chip ID, stable event ID, product paths, provenance, band order, CRS, affine transform, dimensions and valid coverage. Match products by stable chip ID and verify their grids. Preserve raw sources under `data/raw/`.
- **Target mask** uses 0 land, 1 permanent water, 2 candidate floodwater and 255 ignore for the verified subset. Read the [accepted mapping](../decisions/0002-evaluation-and-labels.md) before using it as supervision.
- **Split manifest** assigns chip IDs and event IDs to folds. Assert disjoint event membership before any fitting in the primary evaluation. Record the split hash in downstream runs.
- **Run manifest** records run ID, code revision, dataset and split IDs, configuration, seeds, dependency versions, modality and checkpoint paths. Use the same evaluable pixels for comparable metrics and area estimates.
