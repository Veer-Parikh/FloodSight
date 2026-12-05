# FloodSight model evaluation · 5 December 2026

On the final reserved chip set, the frozen radar-history model reached **81.9% flood precision, 74.2% recall and 0.638 flood IoU**. The original U-Net had 60.5% precision, 73.3% recall and 0.496 IoU on the same pixels. This independent confirmation cleared the working gate.

On 44 newly sampled chips across 11 held-out events, the frozen U-Net reached **60.7% precision and 82.6% recall**. About four in ten pixels it labeled as floodwater were false positives. Changing the decision rule alone made this worse. A CPU spatial-feature model trained on a larger development pool improved flood IoU slightly and recovered some permanent water. Its higher-precision setting missed about half the labeled floodwater.

## Eleven-event benchmark

All rows use the same 1,402,214 evaluable pixels, including 103,278 floodwater pixels. Each outer event is excluded from its model's fitting and validation. Evaluation uses nine fixed 64 × 64 windows per chip, subject to valid data and aligned-overlap masks.

| Model and policy | Flood precision | Flood recall | Flood IoU | Permanent-water IoU |
| --- | ---: | ---: | ---: | ---: |
| Frozen fused U-Net | 60.7% | 82.6% | 0.538 | 0.000 |
| Frozen U-Net, validation-selected flood threshold | 50.6% | 87.2% | 0.471 | 0.000 |
| Frozen U-Net, validation-selected modality ensemble | 46.5% | 69.8% | 0.387 | 0.029 |
| Spatial-feature model, highest scored class | 78.6% | 50.0% | 0.440 | 0.284 |
| Spatial-feature model, validation-selected threshold | 63.8% | 79.2% | 0.547 | 0.358 |

The spatial model used up to 121 development chips across folds, optical water and vegetation indices, and local radar and optical context. The working gate is at least 75% precision and 65% recall, with flood IoU at least as high as the frozen model on the same pixels. None of the 44-chip policies cleared all three requirements. Comparisons use a derived proxy for floodwater and permanent water.

[Threshold study manifest](precision-run.json) · [Spatial model manifest](contextual-run.json)

## Separate confirmation of the single-date models

On 39 new chips from ten events, probability fusion reduced false positives from 83,415 to 24,626 and raised flood IoU by 0.036. It also missed 22,715 additional floodwater pixels. This policy came within 1.5 percentage points of the precision target and 3.1 points of the recall target. Previously downloaded Bolivia chips exhausted the available labeled release for that event.

| Model and policy | Flood precision | Flood recall | Flood IoU | Permanent-water IoU |
| --- | ---: | ---: | ---: | ---: |
| Frozen fused U-Net | 52.2% | 82.6% | 0.470 | 0.000 |
| Spatial-feature model, highest scored class | 72.9% | 59.6% | 0.488 | 0.288 |
| Spatial-feature model, flood threshold 0.50 | 73.0% | 59.0% | 0.484 | 0.287 |
| Equal-weight spatial model and frozen U-Net probabilities | 73.5% | 61.9% | 0.506 | 0.287 |

[Confirmation manifest](precision-confirm-run.json) · [Precision and recall chart](precision-evaluation.png)

## Matched radar history pilot

The earlier radar history was available for the 13 scored chips from India, Nigeria, Somalia and Spain. Both models saw the same contemporaneous RTC radar and optical data. The temporal model additionally received the earlier median backscatter and the change from that median. Each test event was unseen by its model. All rows use the same 439,526 evaluable pixels.

| Model and policy | Flood precision | Flood recall | Flood IoU | Permanent-water IoU |
| --- | ---: | ---: | ---: | ---: |
| Single-date inputs, highest scored class | 67.4% | 67.6% | 0.510 | 0.065 |
| Temporal inputs, highest scored class | 70.6% | 67.2% | 0.525 | 0.065 |
| Single-date inputs, validation-selected threshold | 54.1% | 85.0% | 0.494 | 0.000 |
| Temporal inputs, validation-selected threshold | 69.8% | 88.2% | 0.638 | 0.005 |

With validation-selected thresholds, the temporal model reduced false positives from 9,939 to 5,253 and caught 434 more labeled floodwater pixels. Flood IoU improved in three of the four events with that policy. The smaller argmax gain is also reported because the threshold-selection procedure accounts for part of the measured operational improvement. The pilot has 349 permanent-water pixels, all in India. Ghana and Mekong had insufficient matched radar coverage under the acquisition criteria.

[Histories and coverage](phase4-pairs.json) · [Temporal comparison manifest](phase4-comparison-run.json)


## Confirmed same-platform radar-history model

The next paired experiment scored 654,054 pixels on 21 new chips across India, Nigeria, Pakistan, Somalia, Spain and the USA. Each fold trained on other events and the validation event stayed separate. The acquisition required pre-episode history from the same platform and relative orbit as the current scene. The primary decision uses the highest scored class and needs no validation-derived threshold at inference.

| Model and policy | Flood precision | Flood recall | Flood IoU | Permanent-water IoU |
| --- | ---: | ---: | ---: | ---: |
| Frozen fused U-Net on the paired footprint | 48.7% | 79.4% | 0.432 | 0.000 |
| Single-date inputs, highest scored class | 66.9% | 77.4% | 0.560 | 0.270 |
| Radar-history inputs, highest scored class | **78.2%** | **84.9%** | **0.687** | **0.594** |
| Single-date inputs, validation-selected threshold | 56.9% | 91.6% | 0.541 | 0.000 |
| Radar-history inputs, validation-selected threshold | 58.2% | 91.4% | 0.552 | 0.514 |

The main radar-history policy reduced false positives from 21,280 to 13,168 compared with matched single-date inputs. It had 14,557 permanent-water reference pixels. The higher permanent-water score is support-weighted across the paired set. Permanent water remains poorly supported or unrecovered in some events.

[Confirmation histories](phase4-confirmation-pairs.json) · [Six-event run](phase4-confirmation-run.json) · [Matched frozen reference](phase4-confirmation-frozen.json)


## Focal-loss U-Net and a third chip set

A wider U-Net trained with focal loss used 121 development chips across folds. On the 44-chip benchmark, the validation-selected rule increased flood IoU from 0.538 to 0.586, with 63.1% precision and 89.3% recall. The highest-class decision reached 75.4% precision with 47.3% recall.

On a third set of 36 chips across nine held-out events, combining focal U-Net evidence with the spatial model reached 77.5% precision, 59.2% recall and flood IoU 0.505. The focal U-Net alone reached 64.0% precision, 79.7% recall and the best single-date flood IoU on that set, 0.550. Its matched frozen reference had 59.5% precision, 71.2% recall and flood IoU 0.479. None of the confirmation's single-date policies passed the joint gate.

[Focal training manifest](focal-retrain-run.json) · [Third-set confirmation manifest](focal-confirm-run.json)

## Wider radar coverage

Allowing history from the other Sentinel-1 platform on the same relative orbit added 11 paired test chips in Ghana, Mekong and Sri Lanka. The nine-event comparison covers 32 chips and 1,009,906 evaluable pixels. It reuses the 21 earlier paired test chips and expands their coverage, so the two studies have overlapping samples. Same-platform history remains preferable for the reference raster model. Calibration studies measured different Sentinel-1A and Sentinel-1B responses over calm water. [DLR radiometric comparison](https://elib.dlr.de/134555/)

| Model and policy | Flood precision | Flood recall | Flood IoU | Permanent-water IoU |
| --- | ---: | ---: | ---: | ---: |
| Frozen fused U-Net on the paired footprint | 55.7% | 81.6% | 0.495 | 0.000 |
| Single-date RTC, highest scored class | 64.0% | 57.8% | 0.436 | 0.219 |
| Radar history, highest scored class | **84.4%** | **86.5%** | **0.746** | **0.662** |
| Radar history, validation-selected threshold | 61.3% | 90.8% | 0.577 | 0.632 |

The pooled result is driven by stronger performance in Mekong, Nigeria and the USA. Across the eight events with positive flood reference pixels, median event precision was 62.0% and median recall was 58.3%. Pakistan had 1.7% precision and 12.7% recall despite the strong pooled score. Ghana had zero reference flood pixels on the scored chips. Paraguay had insufficient same-day RTC coverage in these searches.

[Expanded acquisition](phase4-cross-platform-pairs.json) · [Nine-event run](phase4-cross-platform-run.json) · [Matched frozen reference](phase4-cross-platform-frozen.json)

## Final confirmation with frozen model checkpoints

The already trained nine-event radar models were scored without refitting or reselecting a decision rule. The reserve supplied 31 usable chips across eight events and 984,602 evaluable pixels. Twelve chips used an alternate-platform history. The five remaining chips had insufficient paired radar coverage. Nigeria and Bolivia had no unused labeled chips for this reserve.

| Model | Flood precision | Flood recall | Flood IoU | Permanent-water IoU |
| --- | ---: | ---: | ---: | ---: |
| Frozen fused U-Net | 60.5% | 73.3% | 0.496 | 0.000 |
| Single-date RTC | 69.8% | 56.0% | 0.451 | 0.061 |
| Radar history | 81.9% | 74.2% | 0.638 | 0.394 |


The frozen radar-history model reduced false positives from 43,910 to 15,083 and recovered 845 additional true-positive pixels compared with the original U-Net. Its precision and recall were 79.8% and 71.4% on the 19 same-platform chips, and 84.2% and 77.4% on the 12 alternate-platform chips. These two subsets cover different events, so their scores cannot isolate platform effects.

| Held-out event | Flood reference pixels | Flood precision | Flood recall | Flood IoU |
| --- | ---: | ---: | ---: | ---: |
| Ghana | 9,434 | 26.3% | 13.2% | 0.096 |
| India | 20,682 | 90.6% | 94.5% | 0.860 |
| Mekong | 32,481 | 98.1% | 96.5% | 0.948 |
| Pakistan | 4,726 | 32.5% | 33.5% | 0.197 |
| Somalia | 10,978 | 80.4% | 30.2% | 0.282 |
| Spain | 10,702 | 78.6% | 85.4% | 0.693 |
| Sri-Lanka | 1,315 | 28.1% | 64.8% | 0.244 |
| USA | 1,554 | 86.5% | 75.9% | 0.679 |


Pooled precision and recall met the project gate. Ghana, Pakistan and Sri Lanka still show considerable false positives relative to true positives, and Somalia misses most labeled flood pixels. The experiments have reused the Sen1Floods11 event collection across different chip reserves. Independent evaluation on newly gathered events and an improved single-date fallback remain open.

[Final confirmation manifest](phase4-independent-run.json) · [Observation provenance](phase4-independent-pairs.json)

## Map review and local inference

The map review reports where earlier observations changed a decision. On held-out chip Nigeria_600295, the radar-history model added 0.247 km² of predicted floodwater and removed 0.123 km² relative to the single-date model across 2.240 km² of evaluable footprint. The true-positive count rose from 2,286 to 4,544 and the false-positive count fell from 1,627 to 633. This chip illustrates the decision changes spatially.

The local inference command uses the same-platform recipe and writes a georeferenced class mask from an aligned radar-history raster and Sentinel-2 image. The reference checkpoint was fit on 18 development chips. Its full-chip export is a pipeline check. The generalization metrics above are from separate event-held-out models.

[Reference model manifest](phase4-reference-release.json) · [Review and inference runbook](../docs/runbooks/phase4-temporal.md)
