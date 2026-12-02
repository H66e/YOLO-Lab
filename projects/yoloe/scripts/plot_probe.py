"""Replot per-epoch classification loss and final holdout AP from saved probe records."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="Directory produced by train_probe.py")
    parser.add_argument("output", type=Path, help="Output PNG")
    args = parser.parse_args()
    metrics = json.loads((args.source / "summary.json").read_text())
    fig, (loss_ax, ap_ax) = plt.subplots(1, 2, figsize=(8.4, 3.7), layout="constrained")
    colors = ["#166684", "#b75d22", "#6753a3"]
    for i, seed in enumerate((42, 43, 44)):
        details = json.loads((args.source / f"seed{seed}/training.json").read_text())
        epochs = details["epochs"]
        losses = [np.mean([row[2] for row in epoch["batch_losses_box_seg_cls_dfl"]]) for epoch in epochs]
        loss_ax.plot([epoch["epoch"] for epoch in epochs], losses, color=colors[i], marker="o", ms=3, label=f"Seed {seed}")
        ap_ax.scatter(np.array([0, 1]) + (i - 1) * 0.06,
                      [metrics["final_ap_pct"][str(seed)][k] for k in ("bbox", "segm")], color=colors[i], s=28)
    for i, kind in enumerate(("bbox", "segm")):
        zero = metrics["zero_step_ap_pct"][kind]
        ap_ax.plot([i - 0.17, i + 0.17], [zero, zero], color="#232323", lw=2, label="Zero updates" if i == 0 else None)
    loss_ax.set(title="Classification loss", xlabel="Epoch", ylabel="Mean batch loss", xticks=range(1, 9))
    ap_ax.set(title="32-image held-out split", ylabel="COCO AP (0–100)", xticks=[0, 1], xticklabels=["Boxes", "Masks"], xlim=(-0.4, 1.4))
    for ax in (loss_ax, ap_ax):
        ax.grid(axis="y", color="#dddddd", zorder=0)
        ax.legend(fontsize=8)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output, dpi=170)
    plt.close(fig)


if __name__ == "__main__":
    main()
