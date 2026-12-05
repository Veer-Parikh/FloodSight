# FloodSight Phase 3 generalization study

Run `phase3-study-20261203T104923Z-8b4bc398` covered all 11 Sen1Floods11 v1.1 events, with three hand-labeled chips per event and nine fixed 64×64 windows per chip. Each protocol scored the same **1,046,210 valid pixels**. The split changed which events were seen in training while keeping 27 training, three validation and three test chips in every fold. Every test chip appeared exactly once per protocol. See the [study design](../docs/decisions/0007-phase3-study-design.md) and [run manifest](phase3-study-run.json).

## Pooled results

| Test protocol | Inputs and ablation | Macro IoU | Candidate floodwater IoU |
| --- | --- | ---: | ---: |
| Event holdout | Radar | 0.485 | 0.291 |
| Event holdout | Optical | 0.479 | 0.510 |
| Event holdout | Fused control | 0.481 | 0.505 |
| Event holdout | Fused without skips | 0.444 | 0.435 |
| Event holdout | Fused without SWIR | 0.456 | 0.445 |
| Event holdout | Fused, 32-pixel tiles | 0.481 | 0.508 |
| Seen-event chip diagnostic | Fused control | 0.351 | 0.185 |

The fused diagnostic scored **0.320 lower** on candidate floodwater IoU than leave-one-event-out. The direction differed from a simple expectation that seeing an event always helps. The diagnostic also changes the inner validation composition. The sample used one seed, three chips per event and four CPU epochs, so the gap does not isolate a causal effect. The no-skip and no-SWIR ablations reduced pooled floodwater IoU by about 0.070 and 0.060. The sampled 32-pixel result was close to the 64-pixel control.

## Event-level results

All rows represent three chips. The manifest retains the full per-class IoU, Dice, precision, recall and support for each protocol.

| Event | Evaluable pixels | Class-2 positives | Radar holdout IoU | Optical holdout IoU | Fused holdout IoU | Fused chip diagnostic IoU |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Bolivia | 83,691 | 26,028 | 0.801 | 0.558 | 0.845 | 0.088 |
| Ghana | 73,630 | 643 | 0.117 | 0.000 | 0.100 | 0.121 |
| India | 109,264 | 9,831 | 0.265 | 0.465 | 0.386 | 0.341 |
| Mekong | 95,293 | 30,676 | 0.021 | 0.568 | 0.519 | 0.084 |
| Nigeria | 105,340 | 31,828 | 0.502 | 0.902 | 0.782 | 0.002 |
| Pakistan | 79,326 | 603 | 0.123 | 0.041 | 0.067 | 0.087 |
| Paraguay | 110,527 | 11,795 | 0.479 | 0.478 | 0.694 | 0.658 |
| Somalia | 75,373 | 5,185 | 0.107 | 0.483 | 0.400 | 0.476 |
| Spain | 104,124 | 2,132 | 0.041 | 0.043 | 0.048 | 0.041 |
| Sri Lanka | 99,195 | 9,878 | 0.086 | 0.735 | 0.484 | 0.550 |
| USA | 110,447 | 3,301 | 0.000 | 0.387 | 0.322 | 0.313 |

[Per-event comparison chart](phase3-event-comparison.png)

## Error review and area

The gallery uses the five highest and five lowest fused holdout scores among chips with positive class-2 support, with chip ID breaking ties. Bolivia_129334 and Mekong_52610 show broad agreement inside the sampled windows. Ghana_147015 shows misses along thin, winding features. Somalia_989553 shows both false alarms and misses on small patches in an image with bright cloud-like structures. Nigeria_439488 contains cloud-like optical cover and scarce positive targets. These RGB and VH previews support visual inspection of cloud and shadow candidates, but without cloud, urban and terrain annotations they cannot establish error rates for those strata or attribute a dark feature to mountain radar shadow. Urban layover and double-bounce remain relevant failure mechanisms. [ESA on flood extent](https://knowledge-hub-gda.esa.int/eo_capability/flood-extent/) · [UrbanSARFloods paper](https://openaccess.thecvf.com/content/CVPR2024W/EarthVision/papers/Zhao_UrbanSARFloods_Sentinel-1_SLC-Based_Benchmark_Dataset_for_Urban_and_Open-Area_Flood_CVPRW_2024_paper.pdf)

Radar led in Bolivia, while optical led in Nigeria and Sri Lanka. Sentinel-1 can observe through clouds, but the study did not isolate cloud conditions or control for the optical imagery used in hand labeling. The [earlier frozen Bolivia report](phase3-bolivia-holdout.md) covers a separate model and full eligible footprint.

The [11-event area file](phase3-event-area.json) gives predicted, proxy-labeled and evaluable km² on shared sampled coverage. For example, fused predicted 2.377 km² against 0.167 km² in Spain and 2.513 km² against 2.506 km² in Bolivia. Close area totals can conceal spatial errors. These figures refer to the sample footprints.

The upstream CSVs contain 252 train, 89 validation and 90 test chips across the same ten non-Bolivia events, plus a separate 15-chip Bolivia holdout. This study used new event-disjoint assignments and kept the upstream CSVs for provenance. [Dataset documentation](https://github.com/cloudtostreet/Sen1Floods11/blob/master/docs/README.md)

[Local real-chip gallery and runbook](../docs/runbooks/phase3-study.md) · [Public synthetic Space](https://huggingface.co/spaces/veer-parikh/FloodSight)
