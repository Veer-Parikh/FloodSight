# Phase 3 implementation plan

**Goal** Quantify performance on new flood events and ship a reviewable demo.

- [ ] Evaluate leave-one-event-out across eleven available events, tuning on inner training/validation events only. Report any missing folds and reasons. Compare to a seeded random-chip diagnostic and document upstream splits.
- [ ] Report per-event and aggregate class metrics, the flood IoU gap, and sample counts. Compare skip connections, SWIR and patch size under the same evaluation protocol.
- [ ] Review cloud shadows, urban scenes, mountain radar shadows and thin rivers. Build a five-good/five-bad overlay gallery with an explicit selection rule.
- [ ] Estimate predicted and labeled flooded area on identical valid coverage using georeferencing. Test geographic CRS handling and overlapping chips so units and area totals remain valid.
- [ ] Create a read-only Gradio or Streamlit chip demo in `app/` with overlays and area output. Validate missing artifacts and permission to publish examples, then deploy on Hugging Face Spaces.
- [ ] Publish the results table, gallery, live link and write-up on held-out failures and radar versus optical tradeoffs.

Exit gate: a reader can trace the seen/unseen IoU gap to the split, manifest, checkpoints and per-event reports, and reproduce the demo locally.
