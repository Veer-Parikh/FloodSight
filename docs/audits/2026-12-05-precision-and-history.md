# Precision and radar history verification

- Verified 204 distinct chip IDs across the five development subsets, the 44-chip benchmark, and the 39-chip confirmation set. The two new releases pin 332 product files by upstream generation and MD5.
- Recomputed pooled confusion matrices from the 11 frozen U-Net folds, 11 contextual folds and four radar-history folds. Verified the 11 matched frozen and contextual test support vectors and manifest copies against local generated runs. Verified spatial-model checkpoint hashes and the input inventory hashes.
- Checked all 25 successful RTC artifacts by SHA-256. Each has at least 80% joint pixel coverage and two or more distinct earlier UTC dates before the documented cutoff. Compared the four viable events on identical coverage and recorded all 42 attempts, including the failures.
- The finer permanent-water result and published precision targets still require separate checks. Retain the per-event folds and their exact decision policies alongside the pooled numbers.

[Report](../../reports/precision-results.md) · [Chronology configuration](../../config/phase4-chronologies.json)

- Verified the third 36-chip reserve was disjoint from the earlier chip sets. Across all eight labeled subsets, checked 240 unique chip IDs. The three new reserves pin 476 source objects by generation and MD5.
- Recomputed the pooled fold counts, checked chronology and raster digests, and matched original U-Net and temporal coverage vectors in the six-event, nine-event and third-reserve comparisons.
- Verified the guide's local CPU checkpoint and inference. The smoke run produced a one-band WGS84 class mask on all 262,144 pixels of the selected chip. All 57 offline tests passed across the smoke, Phase 1, Phase 2 and Phase 3 profiles. Compose configuration validation passed.
