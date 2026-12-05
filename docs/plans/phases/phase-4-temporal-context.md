# Phase 4 implementation plan

Build an independent earlier radar history to improve separation of longstanding water from water visible during a flood.

- [x] Find earlier dual-polarization Sentinel-1 RTC observations for representative chips, matching orbit direction and relative orbit.
- [x] Read and align earlier radar windows. Validate source-unit metadata, grid geometry and common valid pixels.
- [x] Implement and test an onset-aware median and repeated observation count.
- [x] Independently verify chronology and match the current observation and earlier acquisitions from the same RTC product, orbit and platform. [Acquisition manifest](../../../reports/phase4-pairs.json)
- [x] Compare the single-date and temporal models across four held-out events on 13 chips and paired pixel coverage. [Comparison manifest](../../../reports/phase4-comparison-run.json)
- [x] Confirm the history effect on 21 separate chips across six events. [Run](../../../reports/phase4-confirmation-run.json)
- [x] Recover permanent-water segmentation on the supported six-event benchmark and quantify its effect on flood precision. [Report](../../../reports/precision-results.md)
- [x] Export the map changes and their areas on the verified chip grid. [Runbook](../../runbooks/phase4-temporal.md)
- [x] Test frozen radar-history models on a separate reserve. The pooled policy cleared the precision, recall and IoU targets. [Confirmation](../../../reports/phase4-independent-run.json)
- [x] Fit the local CPU reference and smoke-test full-chip georeferenced inference. [Model lineage](../../../reports/phase4-reference-release.json)
- [ ] Validate newly gathered events, improve weak regions and clear the gate when only single-date imagery is available.

The scope was added after the Phase 3 studies found a persistent permanent-water gap. Phase 4 begins with a catalog and an independently dated, one-chip temporal pilot.

[Verification audit](../../audits/2026-12-04-phase4-temporal.md) · [Pilot results](../../../reports/phase4-temporal-pilot.md)
