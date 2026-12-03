# Phase 2 implementation plan

**Goal** Train comparable segmentation models from versioned data.

- [ ] Implement PyTorch U-Net encoder, bottleneck, transposed-convolution decoder and skip connections in `src/floodsight/models/`. Test spatial alignment, logits shape and a tiny overfit run.
- [ ] Implement masked cross-entropy, Dice and a combined loss. Test ignored pixels, absent classes and wholly invalid batches. Aggregate per-class IoU, Dice, precision, recall and support with a documented zero-denominator rule.
- [ ] Train radar-only, optical-only and stacked inputs with the same eligible chips for direct comparisons. Fit normalization on training events. Apply matched flips and right-angle rotations to inputs and labels.
- [ ] Compare a pretrained ResNet encoder under the same split and metrics. Track seed, band order, parameter counts, versions and checkpoint selection. Publish validation results and learning curves.

Exit gate: the loss and metric tests pass and every reported result resolves to a run manifest and checkpoint. Keep outer test events out of tuning.
