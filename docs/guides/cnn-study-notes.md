# CNN study notes

- Spatial weight sharing lets one kernel detect a feature across image positions. Each output channel combines all input channels across a local window. With stride s, padding p, input length n and kernel length k, the output length is floor((n + 2p − k) / s) + 1.
- The explicit convolution loop exposes receptive fields. Packing windows into rows gives the same computation with matrix multiplication. Overlapping windows contribute multiple times to input gradients and those contributions must be summed.
- Max pooling trades spatial resolution for a larger receptive field in subsequent layers. The backward pass sends gradients to the selected maximum, with matching tie behavior and accumulation when pooling windows overlap.
- Spatial batch normalization estimates each channel's mean and variance over batch and spatial dimensions. A learned scale and shift follow normalization. The exercise implements training-mode forward and backward.
- A classification CNN can collapse spatial information into one prediction per image. Segmentation preserves per-pixel outputs. U-Net's decoder restores resolution and skip connections carry finer spatial features across scales.

[Stanford CS231n notes on convolutional networks](https://cs231n.github.io/convolutional-networks/) · [FloodSight parity audit](../audits/2026-12-03-phase-1-cnn.md)
