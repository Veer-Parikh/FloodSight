# Phase 3 implementation plan

**Goal** Quantify performance on new flood events and ship a reviewable demo.

- [x] Evaluate the frozen Bolivia holdout with validation-selected checkpoints. Record class scores, per-chip results and deduplicated georeferenced area. See the [holdout report](../../../reports/phase3-bolivia-holdout.md).
- [x] Evaluate leave-one-event-out across eleven available events, tuning on inner training/validation events only. Report any missing folds and reasons. Compare to a seeded random-chip diagnostic and document upstream splits.
- [x] Report per-event and aggregate class metrics, the flood IoU gap, and sample counts. Compare skip connections, SWIR and patch size under the same evaluation protocol.
- [x] Review cloud shadows, urban scenes, mountain radar shadows and thin rivers. Build a five-good/five-bad overlay gallery with an explicit selection rule.
- [x] Implement and test EPSG:4326 candidate floodwater area on shared coverage, including aligned chip overlaps.
- [x] Create a read-only local Gradio viewer for real-chip overlays and area. Verify missing-artifact handling. Deploy a synthetic static viewer to Hugging Face Spaces.
- [x] Publish the results table, gallery, live link and write-up on held-out failures and radar versus optical tradeoffs.

- [x] Compare threshold baselines and core U-Nets on matching pixels under both protocols. [Matched results](../../../reports/roadmap-benchmark.md)
- [x] Quantify the effect of missing optical input and write the final case study. [Failure-analysis article](../../guides/why-flood-model-failed.md)

Exit gate: a reader can trace the seen/unseen IoU gap to the split, manifest, checkpoints and per-event reports, and reproduce the demo locally.

Completion evidence: [study results](../../../reports/phase3-results.md), [exit audit](../../audits/2026-12-03-phase3-exit.md), [local gallery runbook](../../runbooks/phase3-study.md) and [public Space](https://huggingface.co/spaces/veer-parikh/FloodSight).
