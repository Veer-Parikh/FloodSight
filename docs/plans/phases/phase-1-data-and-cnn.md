# Phase 1 implementation plan

**Goal** Produce a traceable Sen1Floods11 subset, verified CNN exercises and threshold baselines.

- [x] Implement naive and im2col NumPy convolution forward/backward, max pooling and spatial batch normalization. Check seeded CPU outputs and gradients against PyTorch. See the [CNN audit](../../audits/2026-12-03-phase-1-cnn.md).
- [x] Review the CS231n materials on convolution, pooling and CNN architectures and record study notes.
- [x] Implement the local GeoTIFF inventory with deterministic checksums, coverage and alignment checks. See the [runbook](../../runbooks/local-raster-inventory.md).
- [x] Verify upstream usage terms and release contents, then acquire a few event IDs after dataset opt-in. Validate the local inventory against the acquired chips.
- [x] Audit water/permanent-water alignment and approve the label derivation ADR. Record class and ignored-pixel counts per event. Plot VV/VH, RGB and NIR/SWIR false color with overlays in `notebooks/`.
- [x] Implement an event-disjoint split builder that rejects leaked, unknown and unassigned events and hashes the inventory and split.
- [x] Implement and test the masked binary VH and NDWI baselines. See the [baseline audit](../../audits/2026-12-03-water-baselines.md).
- [x] Freeze a real subset split and fit a VH threshold and a documented Sentinel-2 water-index threshold on training data. Report IoU, coverage and support on identical evaluable pixels. Clearly label binary water metrics if three-class semantics are still unresolved.
- [x] Record a small CPU experiment with a local run manifest. Use a hosted GPU only if later full-scale runs need it and the user opts in.

Exit gate: raster, mask and split checks pass, convolution parity is recorded, and the baseline report includes data and split versions.

Completion evidence: [CNN study notes](../../guides/cnn-study-notes.md), [exit audit](../../audits/2026-12-03-phase1-exit.md), [CPU runbook](../../runbooks/phase1-cpu.md) and [baseline report](../../../reports/phase1-baselines.md).
