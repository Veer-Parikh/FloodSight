# CPU raster inventory and split audit

- Compose configuration validation passed for all profiles.
- `docker compose run --build --rm phase1-tests` passed ten tests in the CPU image. Synthetic GeoTIFFs covered reproducible manifests, hashes, nodata coverage, shifted grids, missing or corrupt products, duplicate chip IDs, escaping paths and CLI output on success and failure.
- Split tests verified stable hashes, event grouping and rejection of overlapping, unknown or unassigned events.
- `docker compose run --build --rm tests` passed the foundation smoke test.
- The first image needed Debian's libexpat1 for the Rasterio wheel. The rebuilt image passed. Rasterio's fixture transform helper emitted a dependency deprecation warning.
- Sen1Floods11 suitability, real-chip alignment and baseline metrics await data access. No GPU was used.
