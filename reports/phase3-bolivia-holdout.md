# Phase 3 initial holdout

The frozen Phase 2 small U-Nets were evaluated on three Bolivia chips (40 eligible patches). The runner chose one checkpoint per modality using Nigeria validation macro IoU before reading Bolivia inputs. All three selected checkpoints use Dice loss. The sample covers 580,118 evaluable pixels and **55.751 km²**. The class-2 proxy labels mark **17.932 km²** as candidate floodwater.

| Inputs | Nigeria validation macro IoU | Bolivia macro IoU | Bolivia candidate floodwater IoU | Predicted candidate floodwater (km²) |
| --- | ---: | ---: | ---: | ---: |
| Radar | 0.368 | **0.433** | **0.500** | 10.593 |
| Optical | 0.548 | 0.224 | 0.00004 | 0.001 |
| Fused | **0.573** | 0.230 | 0.016 | 0.388 |

Radar covered the most candidate floodwater in this holdout. Optical and fused models predicted very little candidate floodwater, and all three had zero permanent-water IoU. These are three-class proxy scores on three chips from one event. The Nigeria comparison is validation versus test. The broader leave-one-event-out and random-chip experiments are still needed to estimate how performance changes across events.

The [run manifest](phase3-bolivia-run.json) records per-chip and event metrics, area totals and checkpoint hashes. The [CPU runbook](../docs/runbooks/phase3-holdout.md) regenerates the nine local prediction and target GeoTIFFs.
