# CPU spatial coverage audit

The spatial command reproduced the frozen history, fixed two-model mean and validation-selected challenger confusion counts on the original 984,602 pixels across all eight held-out events. Within each event it claimed the original valid windows across all chips first. It then scored 5,956,637 additional valid pixels, excluding previously scored coordinates and duplicate aligned overlaps. All models share the same class supports on each footprint.

- Verified the 24 challenger checkpoint hashes and the frozen component checkpoints used for inference. Checked all three pair manifests, original run links and challenger source hashes. Each fold excludes its outer event from fitting and validation, and its fitting and validation chip IDs are disjoint from the reserve.
- Recomputed confusion totals from the per-event counts. Across both footprints the fixed mean reached 88.05% precision, 80.55% recall and 72.61% flood IoU on 6,941,239 labeled pixels. The matched radar-history model reached 83.94% precision, 77.34% recall and 67.37% IoU.
- The two-model mean had the highest pooled flood IoU in the spatial complement. Its advantage over history stayed positive when each event was omitted in turn. The three-model blend had higher precision and slightly higher mean event IoU there, with lower pooled IoU and recall. It did not clear the planned replacement gate.
- Ghana remains the weakest fold for the fixed mean. Its spatial complement contains 27,516 flood pixels predicted as land. In Somalia, 31,642 flood pixels were predicted as permanent water. These errors help prioritize future model work.
- The original windows and their complement share the same acquisitions. The results establish the effect of scoring beyond the original windows on this reserve. Independent-event validation remains open.
- The Docker readiness check and all 76 offline tests passed on CPU. The label-free Pakistan export still matches its recorded output SHA-256.

The archived manifests preserve the original run bytes and hashes. For the evaluation source files named in those manifests, the Windows run copies used LF between lines and CRLF for the final line ending. Git stores LF throughout. To reproduce the original source hashes from the committed blobs, convert only their final LF to CRLF.

[CPU results](../../reports/temporal-cpu-improvement.md) · [Spatial run manifest](../../reports/temporal-spatial-run.json) · [Selection plan](../plans/temporal-cpu-improvement.md)
