# Roadmap closeout

Compare the Phase 1 VH and NDWI threshold baselines and the three core U-Net models on the same pixels from the Phase 3 study. Fit the classical thresholds using each fold's training partition. Reuse the saved event checkpoints and fused seen-event checkpoints. Train the two missing seen-event modality controls with the original configuration, inner checkpoint rule and fixed folds. Report binary surface water for all methods. Retain candidate floodwater separately for the three-class models.

Test how the existing event-held-out models respond when every optical channel is replaced by its corresponding training mean. Use the same fixed windows and pixel validity as the unperturbed runs. Report the change in IoU and the radar-only strategy on those windows. Describe this as a missing-input diagnostic.

Provide the requested failure-analysis article, a results index and a single CPU verification path. Keep the original evidence and the later radar-history confirmation visible in the closeout audit.
