# Class imbalance and flood-area review

These comparisons use separate pinned 22-chip holdouts. Compare each challenger with its control on the same footprint.

| Holdout and recipe | Macro IoU | Candidate floodwater IoU | Permanent-water IoU |
| --- | ---: | ---: | ---: |
| Decision tuning, frozen control | 0.5063 | 0.5535 | 0.0000 |
| Decision tuning, adjusted rule | 0.4927 | 0.5204 | 0.0000 |
| Rare-tile study, frozen control | 0.4812 | 0.4913 | 0.0000 |
| Rare-tile study, specialist | 0.5672 | 0.3411 | 0.4138 |
| Hybrid study, frozen control | 0.4788 | 0.5075 | 0.0000 |
| Hybrid study, specialist | 0.5256 | 0.3535 | 0.2786 |
| Hybrid study, protected flood | 0.4786 | 0.5075 | 0.00008 |

Rare-tile sampling recovered permanent water with a floodwater trade-off. The hybrid preserved every flood decision. It recovered two of 25,291 permanent-water pixels and slightly lowered held-out macro IoU. Keep the frozen fused model as the flood reference and retain rare-tile weights for specialist investigation.

## Georeferenced area review

On the calibration holdout, the frozen model had 5.92% pixel error across the full map and 2.07% on the 82.54% of pixels retained under the fixed validation cutoff. The proxy area fell inside the sensitivity range in 10 of 11 events. India fell outside because accepted pixels contained errors. The 22 local GeoTIFFs carry prediction, proxy reference and review flags in separate bands.

The area range describes the all-dry and all-flooded scenarios for the deferred footprint. Selective classification is an established technique for measuring risk and coverage. FloodSight ties those decisions to georeferenced review pixels and estimates in km². [Selective classification paper](https://papers.neurips.cc/paper/2017/hash/4a8423d5e91fda00bb7e46540e2b0cf1-Abstract.html)

[Area chart](calibration-area.png) · [Rare-tile run](sampling-run.json) · [Hybrid run](hybrid-run.json) · [Interview walkthrough](../docs/guides/floodsight-interview.md)
