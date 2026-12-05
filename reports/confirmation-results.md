# Fresh-chip comparison of class-balanced training

The original Phase 3 fused model had 0.505 pooled candidate floodwater IoU and zero permanent-water IoU. Its floodwater IoU varied from 0.048 in Spain to 0.845 in Bolivia. The original study remains unchanged.

This follow-up compared the frozen fused Dice control with an eight-epoch candidate using weighted cross-entropy plus Dice. Both scored the same 669,218 valid pixels on 22 fresh chips from all 11 events. The candidate was selected by inner-validation macro IoU before reading each matching fresh test fold. The [protocol](../docs/decisions/0008-confirmation-recipe.md) records the acceptance rule.

| Metric on fresh chips | Frozen control | Balanced candidate | Change |
| --- | ---: | ---: | ---: |
| Three-class macro IoU | 0.5363 | 0.5374 | +0.0011 |
| Candidate floodwater IoU | 0.6622 | 0.6658 | +0.0036 |
| Permanent-water IoU | 0.0000 | 0.0000 | 0.0000 |
| Candidate floodwater precision | 0.7452 | 0.7338 | −0.0114 |
| Candidate floodwater recall | 0.8560 | 0.8778 | +0.0219 |
| Median event floodwater IoU | 0.5292 | 0.5126 | −0.0166 |

The candidate passed the pooled rule by a small margin. It found more candidate floodwater at the cost of more false positives. Seven events improved, three regressed and one tied. Both missed all 11,483 permanent-water positives. Treat the candidate as an experimental option. The result gives limited evidence for replacing the reference across events.

| Held-out event | Frozen floodwater IoU | Balanced floodwater IoU | Candidate epoch |
| --- | ---: | ---: | ---: |
| Bolivia | 0.727 | 0.552 | 8 |
| Ghana | 0.000 | 0.030 | 6 |
| India | 0.065 | 0.028 | 5 |
| Mekong | 0.810 | 0.874 | 6 |
| Nigeria | 0.597 | 0.644 | 2 |
| Pakistan | 0.529 | 0.513 | 3 |
| Paraguay | 0.000 | 0.000 | 3 |
| Somalia | 0.770 | 0.793 | 7 |
| Spain | 0.724 | 0.737 | 6 |
| Sri Lanka | 0.269 | 0.275 | 7 |
| USA | 0.105 | 0.107 | 7 |

The new comparison changes loss and training budget together, and uses two chips per event. It does not identify which training change caused the pooled gain. The key unresolved modeling question is how to distinguish current water from historical permanence using independently sourced pre-event observations, while keeping the permanent-water label source out of the inputs.

[Run manifest](confirmation-run.json) · [Reproduction runbook](../docs/runbooks/confirmation-cpu.md)
