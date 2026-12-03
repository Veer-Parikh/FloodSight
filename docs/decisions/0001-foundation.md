# ADR 0001 · Repository, Docker and handoff

**Date** 2026-12-03  
**Status** Accepted for the scaffold

Use one Python package and a dependency-free smoke/test image based on Python 3.11. A shared package lets future runners use the same data contracts and avoids operating separate services during research. A single image with all future ML and demo dependencies would increase build size and force GPU and web decisions early. CPU tests run with standard-library unittest and synthetic fixtures. Add separate build targets when dependencies diverge.

Use Tremor's indexed docs and daily memory pattern. Root assistant adapters link to AGENTS.md so a workflow change only needs one edit.
