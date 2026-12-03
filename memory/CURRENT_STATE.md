# Current state

**Updated** 2026-12-03  
**Status** Phase 1 complete on CPU. [Phase 2](../docs/plans/phases/phase-2-unet.md) is next.

The 12-chip, four-event subset is pinned. The real CPU run validated grids and proxy masks and produced reproducible VH and NDWI scores. See the [baseline report](../reports/phase1-baselines.md) and [exit audit](../docs/audits/2026-12-03-phase1-exit.md).

Start Phase 2 with synthetic U-Net tests and small CPU fixtures. Carry forward the [proxy label semantics](../docs/decisions/0002-evaluation-and-labels.md). Keep raw and generated chip imagery local under the source usage terms.
