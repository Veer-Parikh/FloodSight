# Validation-only decision tuning and flood review

The calibration run used 22 previously unused Sen1Floods11 chips from eleven events. All methods scored the same 657,731 valid pixels with the Phase 3 fused architecture. Every score rule and review cutoff was fitted before scoring its held-out event. [Run manifest](calibration-run.json) · [Protocol](../docs/decisions/0009-validation-calibration-area.md)

## Full-coverage segmentation

| Rule | Macro IoU | Candidate floodwater IoU | Permanent-water IoU |
| --- | ---: | ---: | ---: |
| Frozen fused Dice control | 0.5063 | 0.5535 | 0.0000 |
| Class-balanced checkpoint | 0.5008 | 0.5381 | 0.0000 |
| Validation-selected checkpoint and logit offsets | 0.4927 | 0.5204 | 0.0000 |

The adjusted rule did not transfer to the new event chips and was rejected as a replacement. The reference had 18,834 permanent-water pixels, and all three rules missed them. Four of the eleven inner-validation events in this run had no permanent-water support in the sampled pixels. The rule left the permanent offset at zero when the validation class was absent.

## Flood-area review on the frozen control

Choose a margin cutoff that retains at least 80% of pixels on the inner validation event. Apply it unchanged to the held-out event. The model still produces a map at full coverage. In review mode, the GeoTIFF also flags low-margin pixels for inspection.

| Policy | Retained pixels | Pixel error on retained pixels | Reference area inside sensitivity range |
| --- | ---: | ---: | ---: |
| Control, full map | 657,731 of 657,731 | 5.92% | — |
| Control, review cutoff | 542,876 of 657,731 (82.54%) | 2.07% | 10 of 11 events |

The area endpoints treat every deferred pixel as dry or flooded while holding accepted predictions fixed. The range is a sensitivity analysis. India illustrates the limitation: the range was 1.297–1.804 km² while the proxy label had 0.811 km². Errors on retained pixels can push the reference outside the range. Coverage and pixel error also vary by event. The lower error on retained pixels is a trade-off with coverage.

[Per-event area chart](calibration-area.png) · [CPU reproduction and GeoTIFF export](../docs/runbooks/optimization-cpu.md)
