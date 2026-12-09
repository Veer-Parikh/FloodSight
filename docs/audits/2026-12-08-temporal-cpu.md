# CPU radar-history improvement audit

- Matched the frozen radar-history confusion counts in all eight events and recomputed every pooled confusion matrix. Compared the component and fusion policies on 984,602 pixels from 31 chips.
- Verified that each frozen fold keeps its outer event out of the training and validation roles. The development pool has 71 paired chips with no overlap with the 31-chip reserve. The 26 development RTC artifacts appearing in both manifests have identical SHA-256 hashes.
- Verified a label-free 512 × 512 GeoTIFF export for Pakistan_1036366. Its sidecar records the exact component checkpoints, input hashes, class counts and output hash.
- The fixed equal-weight policy improved flood IoU in seven events, but Ghana remained a weak result. The paired reserve is retrospective. External validation remains open.
- All training and inference operations in these experiments used local CPU containers and the existing dataset artifacts.

- The readiness smoke check and 74 offline tests passed through `infra/verify.py`. The four updated test modules cover the new feature, fitting, fusion, calibration and inference contracts.

[CPU experiment](../../reports/temporal-cpu-improvement.md) · [Plan](../plans/temporal-cpu-improvement.md)
