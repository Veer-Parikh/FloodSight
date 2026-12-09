# 0015. Combine the radar-history and single-date score maps

**Date** 2026-12-08

**Status** Accepted for CPU research inference

The two models use different evidence. The history model observes changes in radar backscatter over time. The single-date model uses current radar and optical imagery and separately estimates surface water and permanent water. Evaluate their equal-weight mean on the same labeled pixels and select the highest-scored class. Freeze both source checkpoints and their training and validation events.

The matched comparison improved flood IoU from 0.638 to 0.685 and mean event IoU from 0.500 to 0.547. Seven out of eight events improved on flood IoU. Ghana remains weak. The CPU raster exporter uses shared input validity and writes class 255 where either component lacks support. The single-date command remains available when historical radar is unavailable.

The 2026-12-09 spatial check supports keeping the fixed two-model mean. It had the highest pooled flood IoU on the 5,956,637 additional pixels. The three-model blend raised precision but missed more floodwater. [Spatial audit](../audits/2026-12-09-temporal-spatial.md)

The reserve was scored in earlier work. Independently gathered events remain necessary for external model selection and validation.

[Results](../../reports/temporal-cpu-improvement.md) · [Inference runbook](../runbooks/phase4-temporal.md#cpu-model-improvement-experiments)
