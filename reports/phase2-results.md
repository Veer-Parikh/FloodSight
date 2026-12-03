# Phase 2 CPU results

Run `phase2-20261203T071818Z-1d9a8863` trained on 83 patches from six Ghana and India chips and validated on 48 patches from three Nigeria chips. All variants used the same 740,841 evaluable validation pixels and a four-epoch budget. Bolivia remains reserved for Phase 3. The targets are land, permanent water and candidate floodwater derived from the hand and historical water layers.

| Model | Inputs | Loss | Epoch selected | Macro IoU | Candidate floodwater IoU |
| --- | --- | --- | ---: | ---: | ---: |
| Small U-Net | Radar | Cross-entropy | 2 | 0.231 | 0.000 |
| Small U-Net | Radar | Dice | 4 | 0.368 | 0.357 |
| Small U-Net | Radar | Combined | 2 | 0.231 | 0.000 |
| Small U-Net | Optical | Cross-entropy | 3 | 0.231 | 0.000 |
| Small U-Net | Optical | Dice | 4 | 0.548 | 0.748 |
| Small U-Net | Optical | Combined | 4 | 0.231 | 0.000 |
| Small U-Net | Fused | Cross-entropy | 2 | 0.231 | 0.000 |
| Small U-Net | Fused | Dice | 4 | **0.573** | **0.794** |
| Small U-Net | Fused | Combined | 2 | 0.231 | 0.000 |
| Random ResNet-18 U-Net | Fused | Combined | 1 | 0.231 | 0.000 |
| Pretrained ResNet-18 U-Net | Fused | Combined | 1 | 0.231 | 0.000 |

Dice produced the best candidate floodwater IoU for each modality. The matched ResNet initialization comparison showed no macro IoU gain under the four-epoch combined-loss budget. Both variants predicted land for every evaluable pixel. Permanent-water IoU rounds to zero across the matrix. The validation event has 2,916 permanent-water pixels, about 0.4% of evaluable coverage. The comparison uses one validation event and one seed.

Per-class Dice, precision, recall, support, band order, model sizes, selected checkpoint hashes and learning histories are in the [run manifest](phase2-run.json). The [learning curves](phase2-learning-curves.png) show the selected epochs. The [CPU runbook](../docs/runbooks/phase2-cpu.md) regenerates the local checkpoints.
