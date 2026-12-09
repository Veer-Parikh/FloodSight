# CPU radar-history improvement

Across 6,941,239 labeled pixels from 31 chips and eight held-out events, the fixed two-model mean reached **88.05% flood precision, 80.55% recall and 72.61% flood IoU**. The matched radar-history model reached 83.94% precision, 77.34% recall and 67.37% IoU. The figures combine the original windows and their disjoint spatial complement on the same acquisitions.

The equal-weight combination of the frozen radar-history and single-date models reached **86.0% precision, 77.0% recall and 68.5% flood IoU**. It detected 2,568 more labeled flood pixels and made 3,589 fewer false-positive predictions than the frozen radar-history model. In this comparison, both models used the same 984,602 labeled pixels on 31 chips from eight held-out events.

| CPU policy | Flood precision | Flood recall | Pooled flood IoU | Mean event flood IoU |
| --- | ---: | ---: | ---: | ---: |
| Frozen radar history | 81.9% | 74.2% | 0.638 | 0.500 |
| Single-date fallback on the paired pixels | 77.8% | 78.7% | 0.643 | 0.516 |
| Fixed high-confidence recovery rule | 81.8% | 76.8% | 0.656 | 0.521 |
| Equal-weight probability mean | **86.0%** | **77.0%** | **0.685** | **0.547** |

The equal-weight combination averages the three class scores and uses the highest one. The original checkpoints and their per-event training exclusions were preserved. The comparison reproduces the frozen radar-history confusion counts exactly. Permanent-water IoU increased from 0.394 to 0.436. The false-positive gain came from fewer land pixels labeled as floodwater, falling from 11,236 to 7,635. Permanent-water pixels marked as floodwater stayed near 3,850. The equal-weight policy is 1.5 percentage points below 70% pooled flood IoU on this reserve.

| Held-out event | Frozen flood IoU | Equal-weight flood IoU | Equal-weight recall |
| --- | ---: | ---: | ---: |
| Ghana | 0.096 | 0.091 | 12.3% |
| India | 0.860 | 0.895 | 94.7% |
| Mekong | 0.948 | 0.964 | 97.4% |
| Pakistan | 0.197 | 0.254 | 31.5% |
| Somalia | 0.282 | 0.450 | 49.4% |
| Spain | 0.693 | 0.707 | 87.0% |
| Sri Lanka | 0.244 | 0.304 | 67.5% |
| USA | 0.679 | 0.708 | 82.4% |

The combination improves flood IoU in seven of eight events. In an event-mix sensitivity check, the pooled IoU gain stayed positive when each event was omitted in turn, ranging from 3.4 to 5.7 percentage points. Ghana declines slightly, and the pooled gain still leaves substantial misses in Ghana, Pakistan and Somalia. The reserve was used in earlier FloodSight studies. These are retrospective event-held-out results on a matched footprint. Validation on a separate external event collection remains open.

[Run manifest](temporal-fusion-run.json) · [Evaluation plan](../docs/plans/temporal-cpu-improvement.md) · [CPU runbook](../docs/runbooks/phase4-temporal.md#cpu-model-improvement-experiments)

## Expanded training and validation-only score adjustment

The CPU retraining study used 71 local development chips. Every fold excluded the outer event and reserved two other events for model and threshold selection. A separate experiment selected an additive flood-score adjustment for the frozen combination using only a shared inner validation event.

| CPU policy | Flood precision | Flood recall | Pooled flood IoU | Mean event flood IoU |
| --- | ---: | ---: | ---: | ---: |
| Frozen two-model mean | 86.03% | 77.03% | 68.46% | 54.65% |
| Expanded pool, original features | 85.78% | 71.16% | 63.65% | 49.28% |
| Scene-relative features | 87.05% | 72.70% | 65.61% | 51.43% |
| Two-stage water and permanent-water model | 86.90% | 74.31% | 66.82% | 52.24% |
| Inner-validation model and threshold selection | 84.53% | 78.38% | 68.55% | 53.65% |
| Validation-adjusted two-model mean | 85.54% | 77.42% | 68.46% | 54.64% |

Inner-validation selection added 1.35 percentage points of recall versus the fixed mean, with a 1.50-point precision loss and a 1.00-point mean event IoU loss. The fixed mean remains the reference. The score adjustment changed only the Spain fold and produced effectively the same pooled flood IoU.

[CPU retraining manifest](temporal-challenger-run.json) · [Validation adjustment manifest](fusion-calibration-run.json)

## Spatial coverage outside the original windows

The original comparison scored 984,602 labeled pixels. This run reproduced its confusion counts and then evaluated 5,956,637 additional labeled pixels outside those windows. Previously scored coordinates took priority when chips overlapped. Each model used the same pixel support.

| CPU policy | Flood precision | Flood recall | Pooled flood IoU | Mean event flood IoU |
| --- | ---: | ---: | ---: | ---: |
| Frozen radar history | 84.26% | 77.84% | 67.96% | 52.97% |
| Fixed two-model mean | 88.37% | 81.11% | **73.28%** | 59.02% |
| Inner-validation-selected challenger | 86.07% | **82.79%** | 73.00% | 58.65% |
| Fixed three-model blend | **89.22%** | 80.29% | 73.19% | **59.21%** |

The two-model mean detected 18,757 more flood pixels and removed 22,133 false positives versus radar history alone on the additional pixels. Its IoU gain stayed between 3.23 and 6.60 percentage points when each event was omitted in turn. The three-model blend traded 0.86 points of precision gain for 0.82 points of recall loss and a 0.09-point pooled IoU loss. It fell short of the replacement gate, so the two-model mean remains the reference.

| Held-out event | Frozen flood IoU | Two-model flood IoU | Two-model recall |
| --- | ---: | ---: | ---: |
| Ghana | 22.51% | 19.61% | 26.73% |
| India | 85.45% | 88.20% | 95.00% |
| Mekong | 95.33% | 96.68% | 98.20% |
| Pakistan | 31.77% | 36.36% | 43.29% |
| Somalia | 34.84% | 55.04% | 56.92% |
| Spain | 68.34% | 70.18% | 85.47% |
| Sri Lanka | 43.77% | 58.33% | 77.43% |
| USA | 41.75% | 47.75% | 66.04% |

The combined 72.61% IoU clears the 70% comparison point on this reserve. The original windows alone remain at 68.46%. Ghana declined on both footprints. On the additional pixels, most Ghana misses were assigned to land, while most Somalia misses were assigned to permanent water. The two footprints share event imagery, acquisition conditions and local label practices. Independent-event validation remains open.

[Spatial run manifest](temporal-spatial-run.json) · [Verification audit](../docs/audits/2026-12-09-temporal-spatial.md)
