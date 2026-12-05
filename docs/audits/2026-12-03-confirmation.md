# Fresh-chip model comparison audit

- Acquired 88 generation-pinned objects totaling 83,190,619 bytes. Repeated acquisition verified all 88 and downloaded zero.
- Verified the 22 chip IDs did not appear in the original 33-chip study. All 11 scored test events were disjoint from their matching training and validation events.
- Recomputed pooled confusion matrices from the 11 folds. Checked matching per-event coverage, inner-validation selected epochs, source digests, 11 saved candidate checkpoint digests and the original control hashes.
- All 33 Docker tests and Compose validation passed, including capped rare-class weights and zero gradient on ignored pixels.
- The [confirmation manifest](../../reports/confirmation-run.json) leaves the original Phase 3 artifacts intact. See the [results](../../reports/confirmation-results.md) for the paired effect sizes and remaining failure.
