# Matched threshold and U-Net comparison

All methods were scored on the same **1,046,210 pixels** from 33 Sen1Floods11 chips. The event-held-out protocol and the seen-event chip diagnostic each have eleven folds. In both protocols, each fold uses 27 training chips, three validation chips and three test chips. The classical thresholds were fit on the training partition alone. The U-Nets selected checkpoints on their validation partitions. Checkpoint hashes and fold-level confusion matrices are in the [run manifest](roadmap-benchmark-run.json).

| Method | Held-out surface-water IoU | Seen-event surface-water IoU | Held-out floodwater IoU | Seen-event floodwater IoU |
| --- | ---: | ---: | ---: | ---: |
| Sentinel-1 VH threshold | 0.585 | 0.578 | — | — |
| Sentinel-2 NDWI threshold | **0.815** | **0.826** | — | — |
| Radar U-Net | 0.562 | 0.466 | 0.291 | 0.159 |
| Optical U-Net | 0.726 | 0.599 | 0.510 | 0.372 |
| Fused U-Net | 0.743 | 0.408 | 0.505 | 0.185 |

Surface water pools permanent water and event floodwater. The thresholds produce only that binary decision. The high optical baseline is relevant to the surface-water task on this sample, whose hand labels used optical information. The single-date fused U-Net had higher held-out floodwater IoU than seen-event floodwater IoU by 0.320 in this run. The two splits have different validation events and training composition, so this observation does not isolate the effect of event exposure.

## When optical data is unavailable

For the diagnostic, every optical band was replaced by its training mean at inference. The checkpoints, radar data, labels and pixel coverage were fixed.

| Method | Original surface-water IoU | Optical unavailable | Original floodwater IoU | Optical unavailable |
| --- | ---: | ---: | ---: | ---: |
| Radar VH threshold | 0.585 | 0.585 | — | — |
| Radar U-Net | 0.562 | 0.562 | 0.291 | 0.291 |
| Optical U-Net | 0.726 | 0.000 | 0.510 | 0.000 |
| Fused U-Net | 0.743 | 0.526 | 0.505 | 0.323 |

The radar-only results are unchanged because those methods receive no optical channels. When the optical input is missing, the VH rule had the best surface-water IoU of the evaluated alternatives. The fused U-Net retained some flood skill, showing that it used radar signal. These are missing-input results. Estimating error under observed cloud or cloud-shadow cover requires independently labeled cloud conditions. Sentinel-1 can still acquire surface measurements through clouds because it uses active C-band radar. [Copernicus Sentinel-1 documentation](https://documentation.dataspace.copernicus.eu/Data/SentinelMissions/Sentinel1.html)

[Failure-analysis article](../docs/guides/why-flood-model-failed.md) · [Reproduction runbook](../docs/runbooks/roadmap-closeout.md)
