# Current state

**Updated** 2026-12-09

**Status** The original CPU research and demo scope is complete. The Phase 4 radar-history model and the new single-date fallback have met the working criteria on their respective reserved-chip evaluations. Regional robustness and validation on a real independent event collection remain research follow-ups.

The same-platform radar-history model reached 78.2% flood precision, 84.9% recall and 0.687 flood IoU on 21 separate chips across six held-out events. The frozen U-Net reached 48.7% precision, 79.4% recall and 0.432 flood IoU on those exact pixels. The larger cross-platform experiment reached 84.4% precision and 86.5% recall across nine events and reuses 21 chips from the smaller comparison. Its existing checkpoints then reached 81.9% precision, 74.2% recall and 0.638 flood IoU on a third reserve of 31 paired chips across eight events. Paired outcomes still vary by region.

A fixed equal-weight combination of the frozen radar-history and single-date checkpoints improved the same 31-chip reserve to 86.0% precision, 77.0% recall and 0.685 flood IoU. Seven of eight events gained flood IoU and mean event IoU rose from 0.500 to 0.547. Ghana remained weak. The combination has a label-free CPU GeoTIFF command and the evidence remains retrospective. [CPU improvement report](../reports/temporal-cpu-improvement.md)

A spatial check reproduced the original window counts and scored 5,956,637 extra pixels on the same acquisitions. Across both footprints, the two-model mean reached 88.05% precision, 80.55% recall and 72.61% flood IoU, versus 83.94%, 77.34% and 67.37% for the frozen radar-history model. CPU retraining, validation-only score adjustment and a three-model blend did not clear the replacement gate. Ghana remains the weakest fold, with 26.73% recall outside the original windows. [Spatial audit](../docs/audits/2026-12-09-temporal-spatial.md)

The local same-platform reference checkpoint and full-chip map are under `reports/generated/temporal-reference-release/`. This checkpoint trains on all 18 development chips. Use the event-fold runs for generalization evidence. The spatial review example is under `reports/generated/history-review-confirm/`.

The working gate is 75% precision, 65% recall and at least matched frozen flood IoU. The two-stage single-date fallback reached 77.8% precision, 76.2% recall and 0.626 flood IoU on 36 chips from nine held-out events. Its label-free inference and the external scoring adapter have local runbooks. The independent dataset evaluation remains open because it needs a compatible, approved data source.

[Roadmap closeout audit](../docs/audits/2026-12-05-roadmap-closeout.md) · [Single-date fallback](../reports/roadmap-fallback.md) · [Evaluation report](../reports/precision-results.md) · [Phase 4 plan](../docs/plans/phases/phase-4-temporal-context.md) · [Precision runbook](../docs/runbooks/precision-recovery.md) · [RTC and inference runbook](../docs/runbooks/phase4-temporal.md) · [Interview walkthrough](../docs/guides/floodsight-interview.md)

The [public Space](https://huggingface.co/spaces/veer-parikh/FloodSight) hosts synthetic examples and the original aggregate study. Real imagery, derived GeoTIFFs and weights are local.
