# Initial Phase 3 verification

- Verified all eleven Phase 2 checkpoint SHA-256 values against the Phase 2 manifest. The exit evidence, frozen split and local raw data were available before implementation.
- The offline CPU holdout verified the split and restored the three validation-selected checkpoints, then evaluated only the three Bolivia chips without optimization.
- Independently reopened all nine GeoTIFFs and checked dimensions, CRS, nodata, paired coverage and confusion counts. All variants shared 580,118 valid pixels and the same labeled and valid areas. No overlap exclusions were necessary for these chips. Synthetic tests exercise aligned and incompatible overlaps and latitude-dependent area.
- Compose validated all profiles. All 29 Docker tests passed across the foundation and three phase suites.
- The initial holdout is one event. It gives a starting point for the remaining [Phase 3 plan](../plans/phases/phase-3-generalization.md).

[Holdout report](../../reports/phase3-bolivia-holdout.md) · [CPU runbook](../runbooks/phase3-holdout.md)
