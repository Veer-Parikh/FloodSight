"""Plot candidate floodwater IoU by event for both Phase 3 fused protocols."""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    run = json.loads(args.manifest.read_text(encoding="utf-8"))
    protocols = run["protocols"]
    holdout = protocols["event_holdout"]["variants"]["fused"]["events"]
    diagnostic = protocols["chip_diagnostic"]["variants"]["fused"]["events"]
    events = sorted(holdout)
    positions = np.arange(len(events))
    figure, axis = plt.subplots(figsize=(9, 5.6), layout="constrained")
    for data, offset, label, color in (
        (holdout, -0.18, "Leave-one-event-out", "#216583"),
        (diagnostic, 0.18, "Seen-event chip split", "#a95f23"),
    ):
        values = [data[event]["metrics"]["classes"][2]["iou"] for event in events]
        axis.barh(positions + offset, values, height=0.32, label=label, color=color)
    axis.set(yticks=positions, yticklabels=events, xlim=(0, 1),
             xlabel="Candidate floodwater IoU", title="Fused U-Net performance by flood event")
    axis.invert_yaxis()
    axis.legend(loc="lower right", framealpha=1)
    axis.grid(axis="x", alpha=0.2)
    axis.set_axisbelow(True)
    figure.savefig(args.output, dpi=150)


if __name__ == "__main__":
    main()
