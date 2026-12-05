# ADR 0007 · Matched CPU generalization study

**Date** 2026-12-03
**Status** Accepted

Freeze three hand-labeled v1.1 chips per event using the source CSV order. Keep the earlier pinned choices for Ghana, India, Nigeria and Bolivia. The study uses 33 chips across the 11 events, with nine fixed windows of 64×64 pixels per chip and the existing common valid-pixel rules. Score only those windows. This reduces the local CPU budget while keeping the same sampled pixels across ablations. In the 32-pixel comparison, quarter the same windows.

The main protocol holds one event out and uses the next event in sorted order for inner validation. The seeded random-chip diagnostic permutes chips within events and distributes them across 11 balanced mixed-event folds. It holds out the same 33 chips once and uses a separate inner validation fold. The test events appear in training for this diagnostic. Both protocols allocate 27 train, three validation and three test chips per fold. The protocols change event overlap and the validation composition, so their score gap is descriptive.

Choose the checkpoint using only the inner-validation macro IoU, with the earlier epoch winning ties. Fit normalization on valid training pixels. Compare radar, optical and fused U-Nets using Dice. Change one factor at a time for the fused skip, SWIR and patch-size ablations. Use the [tracked config](../../config/phase3-cpu.json) for all budgets.

Keep real chip imagery and derived previews local. The local Gradio viewer uses saved real-chip previews. The public [Hugging Face Space](https://huggingface.co/spaces/veer-parikh/FloodSight) uses synthetic masks so the public experience requires no GPU or dataset redistribution.
