# ADR 0011 · Permanent-water overrides with a protected flood mask

**Date** 2026-12-03
**Status** Accepted experiment protocol

Use the original fused model for the flood mask. Allow a rare-tile specialist to switch only control land pixels to permanent water. This preserves candidate floodwater IoU exactly on matched valid pixels. Apply no override whenever validation does not support it.

On each inner validation event, choose a specialist permanent-water score cutoff from 0.20 through 0.95 using the fixed grid in code. Require at least 0.25 permanent-water precision, at most a 0.01 absolute land IoU loss and strict macro IoU improvement. Break ties toward the stricter cutoff. These are validation guards. Performance can change on new events.

Pin two untouched chips per event from the upstream validation or Bolivia files using hashed IDs. Exclude Phase 3 and the three previous follow-up subsets. Compare the hybrid with both component models on common coverage. Keep the control flood output and use the hybrid as the preferred three-class recipe only if the fresh holdout shows a positive macro change and positive permanent-water IoU.
