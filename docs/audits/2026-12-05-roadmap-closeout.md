# FloodSight roadmap closeout audit

The original CPU research and demonstration scope is complete. This audit checked the Project 3 checklist in the parent AI/ML roadmap, the BRD, the phase plans, existing Phase 4 evidence and the latest fallback comparison.

| Requirement | Verified evidence |
| --- | --- |
| F1 · Versioned, aligned dataset and label derivation | Sen1Floods11 inventories, training and held-out masks, class counts, and raster-alignment tests. [Phase 1 exit audit](2026-12-03-phase1-exit.md) |
| F2 · Scratch CNN exercises and threshold baselines | Naive and im2col convolution, pooling, spatial batch normalization, PyTorch gradient parity and two threshold baseline metrics. [Phase 1 CNN audit](2026-12-03-phase-1-cnn.md) · [Matched threshold results](../../reports/roadmap-benchmark.md) |
| F3 · U-Net comparisons | Radar, optical and fused inputs, masked losses, geometric augmentation and pretrained encoder results. [Phase 2 exit audit](2026-12-03-phase2-exit.md) |
| F4 · Generalization and failure analysis | All eleven upstream events, 22 matched folds, both protocols, ablations, missing-optical diagnostic, area and failure analysis. [Phase 3 exit audit](2026-12-03-phase3-exit.md) · [Case study](../guides/why-flood-model-failed.md) |
| F5 · View overlays and area in a demo | Local Gradio gallery and hosted synthetic chip explorer. The live static host returned HTTP 200 for both the explorer and the study page. [Local gallery](../runbooks/phase3-study.md) · [Public Space](https://huggingface.co/spaces/veer-parikh/FloodSight) |
| N1 and N2 · Reproducibility and local CPU operation | Pinned configuration, model lineage, independent event partitions, Docker verification, acceptance documentation and dated changes. [Verification runbook](../runbooks/roadmap-closeout.md) |

## Additional model acceptance

- The frozen radar-history models reached 81.9% precision, 74.2% recall and 0.638 flood IoU on the later paired reserve. [Phase 4 evaluation](../../reports/precision-results.md)
- The single-date fallback reached 77.8% precision, 76.2% recall and 0.626 flood IoU on the 36-chip reserve. Both measurements satisfy ADR 0013 on their own footprints. The fallback retained 4,825 more true positives and generated 25,565 fewer false positives than its matched original U-Net. [Fallback experiment](../../reports/roadmap-fallback.md)
- Verified stored fold checkpoint hashes and pooled confusion counts, as well as identical test coverage among methods. The fallback inference command produced a 512 × 512 WGS84 GeoTIFF and a hashed lineage sidecar for a held-out Pakistan chip.
- The external-event evaluator rejects known event IDs, checks shared raster grids and reports deduplicated coverage. Its synthetic fixture verifies the scoring contract. Real external-event evaluation needs compatible independently sourced imagery and labels, and remains an open research item. [External-event runbook](../runbooks/external-holdout.md)
- Exported a clean staged snapshot without raw data or checkpoints and ran `infra/verify.py`. The readiness smoke check and all 67 offline tests passed.
