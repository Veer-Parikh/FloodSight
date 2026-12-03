# ADR 0005 · Phase 2 CPU comparison

**Date** 2026-12-03
**Status** Accepted

Compare radar (VV/VH), optical (RGB, B8, B11, B12), and fused inputs on identical 128×128 patches and evaluable pixels. Use nonoverlapping tiles and retain tiles with at least one common valid target. Compute per-band mean and scale on valid training pixels only. Mask source-invalid pixels across all modalities. Apply seeded flips and right-angle rotations jointly to inputs and masks during training.

Compare cross-entropy, soft Dice over classes present in the batch, and their equally weighted mean. Fully ignored batches yield zero loss and zero gradient. Accumulate a single confusion matrix before computing validation metrics. A zero denominator produces null, and macro IoU averages classes with ground-truth support. Select the highest Nigeria validation macro IoU, with earlier epochs winning ties. The Bolivia fold remains reserved for Phase 3.

Compare the small U-Net with two fused ResNet-18 U-Nets. The ResNet variants share the same architecture, optimizer, input preprocessing and training budget. One starts from random weights and one uses TorchVision ImageNet weights through layer 3. An RGB-initialized trainable adapter and a full-resolution input skip accept all fused bands. The matched ResNet pair isolates initialization. The small U-Net comparison also changes capacity and architecture. [TorchVision weight definition](https://github.com/pytorch/vision/blob/v0.22.1/torchvision/models/resnet.py)
