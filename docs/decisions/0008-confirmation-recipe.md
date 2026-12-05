# ADR 0008 · Fresh-chip model comparison

**Date** 2026-12-03
**Status** Accepted experiment protocol

The Phase 3 research gate passed, but errors vary sharply across events. The roadmap ends at Phase 3. Keep that study frozen and compare a candidate training recipe using two additional chips per event from the upstream test or Bolivia CSV. Freeze membership by SHA-256 ordering of chip IDs with the prefix `confirmation-v1:`, excluding the original 33 chips.

Use the original per-event 27-chip training and three-chip inner validation sets, fixed 64-pixel sample windows and the same fused architecture. Use the frozen Phase 3 Dice checkpoint as the control. The candidate trains for eight epochs with equally weighted soft Dice and weighted cross-entropy. Estimate cross-entropy weights from training pixel counts using square-root inverse frequency capped at 8. Choose the candidate checkpoint by inner-validation macro IoU before opening the corresponding fresh test rasters.

Report pooled and per-event metrics on the same valid fresh pixels. Prefer the candidate only if pooled macro IoU improves and candidate floodwater IoU does not decline. The comparison tests a training recipe. The extra epochs and class weighting are both different from the control, so this experiment cannot separate their effects.
