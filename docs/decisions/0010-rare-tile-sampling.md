# ADR 0010 · Rare-water tile sampling

**Date** 2026-12-03
**Status** Accepted experiment protocol

Class weights and validation-only logit adjustment did not recover permanent water. Train with wider spatial coverage and reserve one third of sampled tiles per water subtype when it has eligible tiles. A tile is eligible for a subtype at one percent of valid pixels. If an inner training fold lacks qualifying tiles, return that draw quota to the general pool. Keep validation and test unchanged.

The CPU recipe uses all aligned 64-pixel tiles as a training pool, 256 seeded draws per epoch, eight epochs, width 8, and the mean of ordinary cross-entropy and Dice. Use only historical training events for normalization and sampling proportions. Select the earliest maximum inner-validation macro IoU. Score against the frozen fused control on two more pinned unseen chips per event from the upstream validation CSV or remaining Bolivia CSV. The original protocol excludes all three previously evaluated chip sets.

Use a challenger as the default only if both pooled macro IoU and floodwater IoU improve on this paired sample. Permanent-water recovery must be reported independently. Changes to tile coverage, sampling, model width and loss are grouped as a recipe, so no individual component can receive causal credit.
