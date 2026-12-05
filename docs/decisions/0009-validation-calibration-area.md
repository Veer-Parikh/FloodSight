# ADR 0009 · Validation-only decision tuning and flood area sensitivity

**Date** 2026-12-03
**Status** Accepted experiment protocol

The frozen fused model and class-balanced candidate have zero permanent-water IoU. Compare their checkpoints without refitting. Search model choice, a nonnegative permanent-water logit offset and a signed floodwater logit offset. Choose the rule with highest macro IoU on the existing inner validation event, allowing at most a 0.02 absolute reduction in validation floodwater IoU from the original control. Prefer smaller offsets on a tie and leave unsupported classes unadjusted. Keep the Phase 3 patch grid and training normalization.

Select two new chips per event by hashed chip ID from the upstream test or Bolivia list. The selection excludes every chip used for Phase 3 and the first confirmation. Freeze the rule and margin cutoff before scoring each test event. Report all-class metrics on common coverage against both unadjusted checkpoints. Adopt a replacement only with improved pooled macro IoU, useful permanent-water recovery and no loss in pooled floodwater IoU.

The two highest adjusted softmax scores define a decision margin. Choose the largest cutoff retaining at least 80% of labeled inner-validation pixels. On the test event, report actual retention and the WGS84 area obtained under two assumptions for abstained pixels: all dry or all flooded. Remove duplicate valid coverage within an event. The resulting area range measures sensitivity to abstention. It is not a calibrated confidence interval or a guarantee that reference area lies inside it.
