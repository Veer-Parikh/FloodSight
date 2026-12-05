# 0013. Validate flood precision against recall and matched IoU

**Date** 2026-12-05

**Status** Accepted

Pool valid-pixel results across outer events using confusion counts. Report each event alongside the pooled result and keep the event's labels outside model fitting and selection. Require at least 75% pooled precision and 65% recall, with flood IoU no lower than the matched frozen model, before preferring a precision recovery policy. These are project working thresholds. The gate measures agreement with the Sen1Floods11-derived flood proxy on the evaluated pixels.

Use all three measures because higher precision from suppressing flood detections can materially reduce recall. Keep comparisons on the same held-out chips and pixels. Use chronological RTC history only where it aligns with the current observation and at least two earlier valid UTC dates. Publish its matched static comparison and its geographic coverage separately.

[Study plan](../plans/precision-recovery.md) · [Threshold study manifest](../../reports/precision-run.json) · [Paired temporal manifest](../../reports/phase4-comparison-run.json)
