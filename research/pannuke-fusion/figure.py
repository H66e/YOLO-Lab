"""Render the test estimates and paired intervals at both learning rates."""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

from prepare import EVIDENCE


def main():
    fig, axes = plt.subplots(2, 2, figsize=(10, 5.4), width_ratios=(1.2, 1), layout="constrained")
    colors = ("#216b82", "#aa4c28")
    arms = ("head", "conv", "hyperace")
    for row, (folder, lr) in enumerate(((EVIDENCE, "0.001"), (EVIDENCE/"lower-lr", "0.0001"))):
        scores, contrasts = axes[row]
        results = json.loads((folder/"results.json").read_text())
        for i, arm in enumerate(arms):
            for j, seed in enumerate((17, 31)):
                record = results["estimates"][f"{arm}-{seed}"]
                y = 2-i + (-0.10, 0.10)[j]
                correct = 100*record["three_shot_macro"]["pq"]
                swapped = 100*record["swapped_three_shot_pq"]
                scores.plot([swapped, correct], [y, y], color=colors[j], alpha=0.55)
                scores.scatter(correct, y, color=colors[j], s=27, zorder=3)
                scores.scatter(swapped, y, edgecolors=colors[j], facecolors="white", s=27, zorder=4)
        scores.set(yticks=[0, 1, 2], yticklabels=["+ HyperACE", "+ Convolution", "YOLOE head"],
                   ylabel="LR " + lr, ylim=(-0.5, 2.5))
        for i, control in enumerate(("head","conv")):
            comparison = results["paired_contrasts"]["hyperace_minus_"+control]
            lower, upper = np.array(comparison["ci95"])*100
            contrasts.hlines(i, lower, upper, color=colors[0], lw=2)
            contrasts.plot(comparison["mean"]*100, i, "o", color=colors[0])
        contrasts.axvline(0, color="0.45", ls="--", lw=1)
        contrasts.set(yticks=[0,1], yticklabels=["vs. head","vs. convolution"], ylim=(-0.6,1.6))
        for ax in (scores, contrasts):
            ax.spines[["right","top","left"]].set_visible(False)
            ax.grid(axis="x", alpha=0.18)
            ax.tick_params(axis="y", length=0)
    axes[0,0].set_title("Correct (filled) and swapped (open) prompts", fontsize=11)
    axes[0,1].set_title("Paired 95% tile-bootstrap intervals", fontsize=11)
    for scores in axes[:,0]:
        scores.set_xlim(-1, 26)
    axes[1,0].set_xlabel("Three-shot macro mask PQ (points)")
    axes[1,1].set_xlabel("HyperACE difference (PQ points)")
    axes[0,0].legend(handles=[Line2D([], [], color=c, lw=2, label=f"Seed {s}") for s,c in zip((17,31),colors)],
                     loc="lower right", frameon=False, fontsize=8)
    fig.savefig(EVIDENCE/"comparison.png", dpi=165)
    plt.close(fig)


if __name__ == "__main__":
    main()
