# ADR 0003 · Local CPU workflow and raster inventory

**Date** 2026-12-03  
**Status** Accepted

The local device has no GPU. Phase 1 raster validation, CNN parity, threshold baselines and a small experiment use CPU. Hosted acceleration is optional for later full-scale experiments.

The inventory consumes an explicit chip and event list with source-declared band order. It rejects grid mismatches instead of resampling during inventory. Automatic pairing from filenames can hide missing or ambiguous products, and reprojection changes the pixels being checked. Any future alignment transformation belongs in a derived-data step with its own provenance. Internal GeoTIFF metadata and masks keep the inventory bound to the same bytes recorded by the hashes.

See the [inventory runbook](../runbooks/local-raster-inventory.md).
