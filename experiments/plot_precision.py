"""Render the paired, fixed-operating-point precision and recall results."""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter


def scores(path):
    report = json.loads(path.read_bytes())
    pooled = report["pooled"]
    if "metrics" in pooled:
        return {"frozen": pooled["metrics"]["classes"][2]}
    return {name: row["metrics"]["classes"][2] for name, row in pooled.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reports", type=Path, default=Path("reports"))
    parser.add_argument("--output", type=Path, default=Path("reports/precision-evaluation.png"))
    args = parser.parse_args()
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
    frozen = "#596575"
    spatial = "#067563"
    fusion = "#255cb5"
    panels = [
        ("44 chips · 11 held-out events", [
            (scores(args.reports / "precision-run.json"), "frozen_argmax", "Frozen U-Net", frozen, "o"),
            (scores(args.reports / "contextual-run.json"), "contextual_argmax", "Spatial model", spatial, "s"),
            (scores(args.reports / "contextual-run.json"), "contextual_precision", "Spatial model + threshold",
             spatial, "^"),
        ]),
        ("39 separate chips · 10 events", [
            (scores(args.reports / "precision-confirm-run.json"), "frozen_argmax", "Frozen U-Net", frozen, "o"),
            (scores(args.reports / "precision-confirm-run.json"), "contextual_argmax", "Spatial model", spatial, "s"),
            (scores(args.reports / "precision-confirm-run.json"), "equal_probability_mean", "Probability fusion",
             fusion, "D"),
        ]),
        ("21 paired chips · 6 events", [
            (scores(args.reports / "phase4-confirmation-frozen.json"), "frozen", "Frozen U-Net", frozen, "o"),
            (scores(args.reports / "phase4-confirmation-run.json"), "rtc_static_argmax", "Single-date RTC", spatial, "s"),
            (scores(args.reports / "phase4-confirmation-run.json"), "rtc_temporal_argmax", "Radar history",
             fusion, "D"),
        ]),
    ]
    fig, axes = plt.subplots(1, 3, sharey=True, figsize=(13.4, 4.8), layout="constrained", facecolor="#f7f9fb")
    for axis, (title, points) in zip(axes, panels):
        axis.set_title(title, fontweight="bold", pad=10)
        axis.set_facecolor("#ffffff")
        axis.fill_between([.65, .92], .75, .9, color="#dff0e9", zorder=0)
        axis.axhline(.75, color="#9aa6b1", linestyle=":", linewidth=1)
        axis.axvline(.65, color="#9aa6b1", linestyle=":", linewidth=1)
        for data, name, label, color, marker in points:
            score = data[name]
            axis.scatter(score["recall"], score["precision"], color=color, marker=marker,
                         edgecolor="white", s=110, linewidth=1, label=label, zorder=3)
        axis.set(xlim=(.42, .92), ylim=(.45, .9), xlabel="Floodwater recall")
        axis.xaxis.set_major_formatter(PercentFormatter(1, decimals=0))
        axis.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
        axis.grid(alpha=.18)
        axis.legend(loc="lower left", frameon=True, framealpha=.92, fontsize=8, scatterpoints=1, labelspacing=.55)
    axes[0].set_ylabel("Floodwater precision")
    fig.suptitle("FloodSight · Precision and recall on held-out chips",
                 x=.03, ha="left", fontweight="bold", fontsize=15)
    fig.supxlabel("Shading marks the precision and recall targets. The model must also match the frozen flood IoU.",
                  fontsize=9)
    fig.savefig(args.output, dpi=180)


if __name__ == "__main__":
    main()
