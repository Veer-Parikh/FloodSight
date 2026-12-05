"""Plot event-level area sensitivity from a completed calibration run."""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    events = json.loads(args.run.read_text(encoding="utf-8"))["events"]
    names = sorted(events)
    rows = [events[name]["control_area"] for name in names]
    y = range(len(names))
    figure, axis = plt.subplots(figsize=(8.6, 5.2), layout="constrained")
    axis.hlines(y, [row["classified_flood_km2"] for row in rows],
                [row["possible_flood_km2"] for row in rows],
                color="#306a8b", linewidth=5, alpha=0.65, label="Abstention sensitivity")
    axis.scatter([row["full_flood_km2"] for row in rows], y, color="#123b65",
                 s=27, marker="s", label="Full control prediction", zorder=3)
    axis.scatter([row["labeled_flood_km2"] for row in rows], y, color="#9a391d",
                 s=27, label="Proxy label", zorder=4)
    axis.set(yticks=list(y), yticklabels=names, xlabel="Candidate floodwater area (km²)",
             title="How deferred pixels change estimated flood extent")
    axis.set_xlim(left=0)
    axis.invert_yaxis()
    axis.legend(loc="lower right", fontsize=9)
    axis.grid(axis="x", alpha=0.22)
    axis.set_axisbelow(True)
    figure.savefig(args.output, dpi=150)


if __name__ == "__main__":
    main()
