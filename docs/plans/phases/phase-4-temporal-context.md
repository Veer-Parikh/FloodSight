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
- [x] Clear the pooled gate using a single-date fallback on the 36-chip reserve. [Fallback results](../../../reports/roadmap-fallback.md)
- [x] Provide an aligned external-event scorer and exercise it on a synthetic fixture. [External runbook](../../runbooks/external-holdout.md)
- [x] Improve the paired reserve using a fixed CPU combination and export a full-chip map. [CPU comparison](../../../reports/temporal-cpu-improvement.md)
- [x] Compare CPU retraining and frozen-model combinations on the original windows and their spatial complement. [Spatial audit](../../audits/2026-12-09-temporal-spatial.md)
- [ ] Validate the frozen model family on independently gathered real events and improve the lowest-scoring regions.

The scope was added after the Phase 3 studies found a persistent permanent-water gap. Phase 4 begins with a catalog and an independently dated, one-chip temporal pilot.

[Verification audit](../../audits/2026-12-04-phase4-temporal.md) · [Pilot results](../../../reports/phase4-temporal-pilot.md)
