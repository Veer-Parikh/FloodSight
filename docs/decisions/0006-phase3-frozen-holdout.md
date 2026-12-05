# ADR 0006 · Initial Phase 3 frozen holdout

**Date** 2026-12-03
**Status** Accepted for the initial holdout

Score the Phase 2 small U-Nets on the existing Bolivia test fold. Select one checkpoint per modality by Phase 2 Nigeria validation macro IoU, with alphabetical variant name breaking ties. Restrict the initial comparison to small U-Nets to hold the architecture constant. Reuse checkpoint hashes, training means and scales, band ordering, patch size and validity rules. Do not use Bolivia to update those choices.

Count class 2 only for candidate floodwater area. Compute WGS84 ellipsoid area between each row’s latitude bounds on the verified north-up EPSG:4326 grids. Predictions and proxy labels share one evaluable footprint. Process chips in stable chip-ID order within each event and count the first valid observation at an aligned overlapping pixel. Reject overlaps on incompatible pixel grids rather than report a potentially double-counted area.

The small-subset result establishes a frozen reference before leave-one-event-out and random-chip diagnostics. See the [CPU runbook](../runbooks/phase3-holdout.md).
