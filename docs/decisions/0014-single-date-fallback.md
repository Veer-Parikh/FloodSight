# 0014. Use a two-stage model for the single-date fallback

**Date** 2026-12-05

**Status** Accepted for the CPU research workflow

A single-date map still needs to distinguish water from land and permanent water from event inundation. Earlier one-stage classifiers shifted the precision and recall trade-off without clearing the joint gate on the reserved chips. The new model fits a binary surface-water classifier and a second classifier for permanent water among wet examples. Their products yield the three class scores. Scene-relative features use only the current chip. Freeze the model thresholds using other events, and compare on the same pixels as the original U-Net.

Use validation-selected thresholds for the fallback. On this reserve the highest-score policy improved precision but missed its recall target. The validation-selected policy reached 77.8% precision, 76.2% recall and 0.626 flood IoU. Preserve class 255 wherever either input is unavailable. The existing temporal model remains the preferred research path where suitable pre-event radar is available. Both outcomes depend on event mix and require additional external evidence.

[Matched results](../../reports/roadmap-fallback.md) · [Runbook](../runbooks/roadmap-closeout.md#single-date-fallback)
