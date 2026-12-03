# ADR 0002 · Event holdouts and target semantics

**Date** 2026-12-03  
**Status** Accepted for the Phase 1 subset

Use event-disjoint validation and test for claims about geographic generalization. Keep a random-chip split as a diagnostic. Fit thresholds and preprocessing on training events alone.

The verified hand mask has codes −1 invalid, 0 dry and 1 water. The aligned JRC-derived layer has codes 0 and 1. Derive these research targets:

| Hand | JRC | Target |
| --- | --- | --- |
| 0 | 0 | 0 land |
| 1 | 1 | 1 permanent water |
| 1 | 0 | 2 candidate floodwater |
| 0 | 1 | 255 ignore, historical conflict |
| Invalid or masked input | Any | 255 ignore |

Candidate floodwater can include seasonal or unmapped historical water. Treat the mask as derived supervision. Preserve the native binary label for the baseline comparison. [Dataset documentation](https://github.com/cloudtostreet/Sen1Floods11/blob/master/docs/README.md) · [Phase 1 audit](../audits/2026-12-03-phase1-exit.md)
