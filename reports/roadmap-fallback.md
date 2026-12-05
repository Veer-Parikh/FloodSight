# Single-date radar and optical fallback

The CPU fallback reached **77.8% flood precision, 76.2% recall and 0.626 flood IoU** on 36 reserved chips from nine held-out Sen1Floods11 events. It cleared the project's 75% precision, 65% recall and matched-IoU targets. All methods below used the same 1,153,503 labeled pixels in the fixed-window reserve. The fallback cut false positives from 46,406 to 20,841 and recovered 4,825 additional reference flood pixels compared with the original fused U-Net.

| Policy | Flood precision | Flood recall | Flood IoU | Permanent-water IoU |
| --- | ---: | ---: | ---: | ---: |
| Frozen fused U-Net | 59.5% | 71.2% | 0.479 | 0.000 |
| Two-stage, highest-scored class | 79.3% | 60.5% | 0.522 | 0.143 |
| Two-stage, validation-selected flood threshold | **77.8%** | **76.2%** | **0.626** | **0.105** |

The two-stage model estimates surface water first. Among wet observations it then estimates whether the water is permanent. It uses single-date radar and optical features, including within-chip contrast. Both stages use a single contemporaneous radar and optical pair. Two inner validation events set the threshold, and the outer event stays out of both fitting and threshold selection. The 204-chip development pool excludes the 36-chip reserve. Earlier single-date experiments also used that reserve for evaluation. The new result is a matched comparison within the existing collection.

## Event variation

| Held-out event | Flood reference pixels | Flood precision | Flood recall | Flood IoU |
| --- | ---: | ---: | ---: | ---: |
| Ghana | 9,434 | 14.1% | 10.9% | 0.065 |
| India | 20,682 | 91.3% | 95.1% | 0.872 |
| Mekong | 32,481 | 95.8% | 87.6% | 0.843 |
| Pakistan | 4,726 | 72.5% | 47.4% | 0.402 |
| Paraguay | 3,792 | 78.9% | 16.4% | 0.157 |
| Somalia | 10,978 | 85.7% | 97.0% | 0.834 |
| Spain | 10,702 | 67.8% | 76.1% | 0.559 |
| Sri Lanka | 1,315 | 38.2% | 50.1% | 0.277 |
| USA | 1,554 | 28.3% | 94.0% | 0.278 |

Use this fallback when compatible contemporaneous radar and optical products are available and historical radar is unavailable. High-support events drive the pooled gain. Event-level performance remains uneven. A real external event collection remains unmeasured.

[Fold manifest](roadmap-fallback-run.json) · [Training and inference runbook](../docs/runbooks/roadmap-closeout.md#single-date-fallback)
