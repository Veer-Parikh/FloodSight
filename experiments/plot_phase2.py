"""Render learning curves from a completed Phase 2 run manifest."""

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
    run = json.loads(args.run.read_text(encoding="utf-8"))

    figure, axes = plt.subplots(4, 3, figsize=(13, 11), sharex=True, layout="constrained")
    for axis, (name, variant) in zip(axes.flat, sorted(run["variants"].items())):
        history = variant["history"]
        epochs = [row["epoch"] for row in history]
        axis.plot(epochs, [row["train_loss"] for row in history], color="#2f5ca8", label="Training loss")
        axis.plot(epochs, [row["val_loss"] for row in history], color="#c67522", label="Validation loss")
        axis.set_title(name, fontsize=10)
        axis.set_ylabel("Loss")
        axis.set_xlabel("Epoch")
        score_axis = axis.twinx()
        score_axis.plot(epochs, [row["val_macro_iou"] for row in history], color="#17795a",
                        marker="o", markersize=3, label="Validation macro IoU")
        score_axis.set_ylim(0, 1)
        score_axis.set_ylabel("Macro IoU")
        axis.axvline(variant["best_epoch"], color="#666666", linestyle=":", linewidth=1)
        if axis is axes.flat[0]:
            lines = axis.lines[:2] + score_axis.lines
            axis.legend(lines, [line.get_label() for line in lines], fontsize=7, loc="best")
    axes.flat[-1].axis("off")
    figure.suptitle("FloodSight Phase 2 CPU learning curves")
    figure.savefig(args.output, dpi=140, facecolor="white")


if __name__ == "__main__":
    main()
