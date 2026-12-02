"""Plot the measured mask coverage and within-tile AUC of the frozen HyperACE fits."""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from candidate_score import OUT


def main():
    result = json.loads((OUT/"results.json").read_text())["estimates"]["hyperace"]
    fig, (coverage, ranking) = plt.subplots(1, 2, figsize=(10, 4.2), layout="constrained")
    colors = ("#16758a", "#b55324")
    stages = ("all_iou50", "above_threshold", "final")
    for c, name in enumerate(("Inflammatory", "Epithelial")):
        rates = 100*np.array([result["coverage"][stage][c] for stage in stages])
        pos = np.arange(3) + (c-.5)*.30
        coverage.barh(pos, rates, .26, color=colors[c], label=name)
        for y, rate in zip(pos, rates):
            coverage.text(rate+1, y, f"{rate:.1f}", va="center", fontsize=8)
    coverage.set(yticks=range(3), yticklabels=["All anchors", "Score > 0.05", "Final masks"],
                 xlabel="Annotated nuclei covered (%)", xlim=(0, 102), title="Mask coverage at IoU > 0.50")
    coverage.invert_yaxis()
    coverage.legend(frameon=False, fontsize=8, loc="lower right")

    probability = np.array(result["auc_by_seed_bank"]).ravel()
    logit = np.array(result["logit_auc_by_seed_bank"]).ravel()
    groups = [f"Seed {s} · bank {b}" for s in (17, 31) for b in (1, 2, 3)]
    y = np.arange(len(groups))
    ranking.axvline(.5, color="#666", lw=1, ls="--")
    ranking.hlines(y, probability, logit, color="#90989d", lw=1.5)
    ranking.scatter(probability, y, s=45, color=colors[0], label="Probability difference", zorder=3)
    ranking.scatter(logit, y, s=45, marker="D", color=colors[1], label="Logit difference", zorder=3)
    ranking.set(yticks=y, yticklabels=groups, xlabel="Mean within-tile AUROC", title="Ranking on fixed, matched masks",
                xlim=(.34,.82), ylim=(6.4,-.6))
    ranking.legend(frameon=False, fontsize=8, loc="lower center", ncol=2, columnspacing=.8)
    for ax in (coverage, ranking):
        ax.spines[["top","right","left"]].set_visible(False)
        ax.tick_params(axis="y", length=0)
    fig.savefig(OUT/"coverage-and-ranking.png", dpi=170)
    plt.close(fig)


if __name__ == "__main__":
    main()
