# Phase 4 temporal data verification

- Rechecked all 50 catalog entries against their search dates and confirmed the recorded asset URLs are unsigned. All 11 events have at least two scene candidates.
- Reopened the 11 aligned dual-polarization GeoTIFFs. Each matches its expected scene, grid, checksum and 262,144 valid paired pixels.
- Reopened the Spain median artifact and checked its checksum, geometry, three distinct UTC observation dates and support count of three at every pixel. Those dates are strictly before the independent chronology cutoff.
- Transient per-asset signing failures were resolved by bounded retries and reuse of the provider container token within each command.
- Compose validation and 46 Docker tests passed across all suites. Tests cover orbit and time filtering, shape and nodata preservation, unsigned URLs, same-day slices and input cutoffs.

[Catalog and temporal results](../../reports/phase4-temporal-pilot.md) · [Reproduction runbook](../runbooks/phase4-temporal.md)
