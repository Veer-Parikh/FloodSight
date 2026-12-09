# CPU radar-history improvement

- Use the local paired artifacts from the first pilot and the wider nine-event study to expand development. Hold out the 31-chip final paired reserve. Keep its event out of fitting and threshold selection in each fold, and reconstruct the frozen baseline on the same pixels.
- Reserve the next two available development events in sorted cyclic order for inner validation. Compare the published policy, a larger-pool retrain with the original features, a model with within-chip radar/optical contrast and changes relative to the scene, and a model that separately estimates water and permanent water.
- Select among the new policies using only the inner events. Compare argmax and flood cutoffs 0.25 to 0.65 in steps of 0.10. Prioritize pooled precision of at least 75% and recall of at least 65%, then mean event flood IoU over inner events with positive support. Rank argmax policies alone if none meet both targets.
- Report pooled and mean per-event flood IoU, coverage and every event score. The working improvement gate is more flood IoU than the matched frozen reference, precision and recall at the existing floors, and mean event IoU at least equal to the frozen reference. Also report progress toward 70% pooled IoU. The final reserve was used in earlier studies, so describe this as a retrospective benchmark and preserve a need for independent external validation.
- Run on the existing offline contextual Docker service. Verify feature masking, event isolation, checkpoint hashes and confusion totals before reporting outcomes.

As a separate experiment, combine the existing frozen history and single-date models on the same paired footprint. Compare an equal probability mean and a fixed recall rule that adds a flood prediction only when the single-date class-2 score clears both 0.65 and its saved validation threshold, and the temporal score is at least 0.20. Score the unchanged component models on the same pixels and confirm that frozen history reproduces every reference confusion count.

## Validation-only operating-point experiment

For each stored fusion fold, find the shared inner validation event held back by both components. Test a fixed additive flood-score bias grid on its labeled pixels, with the same precision and recall floors. Require at least one percentage point of validation flood IoU gain to move away from the equal-mean argmax. Freeze the rule for the associated outer event and report the matched metrics. The equal-mean rule remains the fallback when validation coverage cannot support a bias. A replacement must increase pooled flood IoU, preserve mean event IoU relative to the fixed mean, and meet both precision and recall floors.

## Spatial coverage check

Reproduce the fixed-window counts for all eight events, then score the valid pixels outside those windows on the same 31 chips. Deduplicate aligned overlaps within each event and give the previously scored footprint priority across all chips. The remaining pixels form a spatial comparison on the same held-out acquisitions. They do not add independent events.

Evaluate the frozen history model, the fixed two-model mean, the inner-validation-selected challenger with its stored threshold, and a fixed combination that averages the two-model mean with the selected challenger’s raw class probabilities. The fixed combination gives the frozen history and single-date models 25% weight each and the challenger 50%. Freeze the recipe before evaluating the outside-window pixels. A new policy must improve pooled IoU on the outside-window comparison, preserve mean event IoU there and meet the 75% precision and 65% recall floors. Publish both footprints and all event metrics.
