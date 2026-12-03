# CPU water baseline audit

`docker compose run --rm phase1-tests` passed 13 tests, including three new baseline tests. Synthetic inputs covered unsigned optical arithmetic, invalid NDWI, tied cutoff scores, shared holdout coverage, absent training classes, undefined IoU and incompatible shapes. Dataset access and real baseline results remain open in the [Phase 1 plan](../plans/phases/phase-1-data-and-cnn.md).
