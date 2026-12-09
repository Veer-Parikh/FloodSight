# Interview walkthrough

## A 30-second answer

> I built FloodSight to measure how a satellite segmentation model behaves on flood events it never trained on. The difficult part was distinguishing event water from historical permanent water, especially when the latter was scarce. I tested class weighting, validation-only logit adjustments and oversampling of rare-water tiles on separate held-out chips. I also made the system flag ambiguous pixels and report how much the estimated flood area changes depending on those pixels, so a reviewer sees where the map needs inspection.

## Likely follow-ups

**What sets the project apart?** The output includes a review footprint and an area sensitivity range in km². Count confident candidate floodwater for the lower endpoint. Add the area of every deferred pixel for the upper endpoint. Compute both on the same valid WGS84 footprint and count aligned overlaps once. A reviewer can prioritize the deferred footprint before trusting a single number.

**Is the range a 95% confidence interval?** It describes two scenarios for deferred pixels. Accepted predictions can still be wrong. Check actual retention, error among retained pixels and whether the reference area falls inside the range on new events. Distinguish a lower error rate on the retained subset from a better full-coverage segmentation model.

**How did you avoid leakage?** Training, inner validation and outer holdout are separated by flood event. Normalization and tile sampling use training events. The checkpoint and score-margin cutoff come from validation. Additional experiments use distinct pinned test chips. The JRC historical mask helps define the proxy target and stays out of image inputs.

**Why can permanent water still be hard?** Permanent water is a temporal property. A one-date radar or optical view can make longstanding water look like recent inundation. Without independent pre-event imagery, a larger class weight can alter decision frequency without learning water history. FloodSight builds a median from independently dated earlier radar, checks repeated support per pixel, and compares it with the current radar observation on the same map grid. The six-event confirmation improved flood precision from 66.9% to 78.2% and permanent-water IoU from 0.270 to 0.594 on matched pixels. I can export the exact places where earlier evidence added or removed a flood decision, with the corresponding area in square kilometers. The historical-water label source stays out of the input. [Evaluation](../../reports/precision-results.md)

**Why combine two models?** The radar-history model learns changes in backscatter. The single-date model separately estimates surface water and its likelihood of being permanent, using the current radar and optical scene. Averaging their class scores on the same 6.94 million held-out pixels raised flood IoU from 67.37% to 72.61%. The combination found 21,325 more labeled flood pixels and produced 25,722 fewer false alarms. Ghana remained a weak fold, and I keep regional results alongside the pooled score. [CPU experiment](../../reports/temporal-cpu-improvement.md)

**Why choose a recipe using macro IoU and candidate floodwater IoU?** Macro IoU assigns equal weight to each supported class even when land dominates pixel accuracy. Candidate floodwater IoU keeps the primary use case visible when one class improves at another's expense. Compare both on identical valid pixels before preferring a model.

**What experiment failed?** Validation-only adjustments to the logits reduced held-out floodwater IoU from 0.554 to 0.520 on the fresh calibration set and did not recover permanent water. I kept those logits out of the default predictions and reported abstention separately.

[Area review evidence](../../reports/calibration-results.md) · [Spain pilot evidence](../../reports/phase4-temporal-pilot.md)
