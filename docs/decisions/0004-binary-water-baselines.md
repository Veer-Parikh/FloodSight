# ADR 0004 · Binary surface-water baselines

**Date** 2026-12-03  
**Status** Accepted for the Phase 1 binary comparison

Use low Sentinel-1 VH backscatter and high Sentinel-2 NDWI as the two baseline rules. NDWI is (green − NIR) / (green + NIR), using B3 and B8 in the same reflectance scaling. [McFeeters, 1996](https://doi.org/10.1080/01431169608948714)

Fit cutoffs by maximizing water IoU on pixels with binary labels and valid scores in both modalities from training events. If IoU ties, choose the stricter cutoff. Compare frozen cutoffs on the same eligible validation or test pixels. Report labeled count, evaluated count, water support and coverage. An empty union yields undefined IoU. Exclude masked, nonfinite and nonbinary values, and exclude zero denominators from NDWI.

The baseline predicts surface water. Three-class target derivation is tracked in [ADR 0002](0002-evaluation-and-labels.md).
