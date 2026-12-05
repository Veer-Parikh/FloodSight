# ADR 0012 · Independent earlier radar observations

**Date** 2026-12-04
**Status** Accepted for the data pilot

Earlier radar imagery is independent of the historical water mask used to define targets. Discover Sentinel-1 RTC scenes with VV and VH on the same orbit direction and relative orbit as the source event acquisition. Start discovery 120 days before that acquisition and end 30 days before it. Confirm footprint coverage after reprojection. A dataset acquisition date is an observation date, so those searches produce earlier candidates only.

For temporal inputs, document a conservative UTC cutoff before the episode using a location-matched external chronology. Require at least two jointly valid observations per pixel. Record source identifiers, times, processing metadata, grid and checksums. Preserve products in native source units. A matched-orbit crop can still come from a different processing chain, so defer cross-product subtraction until radiometric comparability is checked.

Spain is the first pilot. AEMET dates the September 2019 episode in Alicante and documents the DANA entering late on 9 September. The pilot uses the start of that day as its conservative cutoff. [AEMET event chronology](https://aemetblog.es/2019/09/26/analisis-meteorologico-y-climatico-temporal-de-precipitaciones-torrenciales-septiembre-de-2019-en-la-comunidad-valenciana/) · [Planetary Computer data access](https://planetarycomputer.microsoft.com/docs/concepts/sas/)
