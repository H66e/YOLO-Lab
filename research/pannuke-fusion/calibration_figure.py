"""Draw the frozen held-out results from measured JSON and per-image counts."""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from calibration_study import OUT
from prepare import file_hash, write_json


def main():
    report = json.loads((OUT / "results.json").read_text())
    audit = json.loads((OUT / "audit.json").read_text())
    assert audit["results_sha256"] == file_hash(OUT / "results.json")
    methods = ("baseline", "raw", "rank", "rank-hard")
    names = ("Tuned baseline", "Raw logits", "+ Within-image rank", "+ Hard negatives")
    colors = ("#768981", "#b86c4b", "#d39a46", "#287c78")
    fig, axes = plt.subplots(2, 2, figsize=(11.7, 8), layout="constrained")
    for c, title in enumerate(("Inflammatory nuclei", "Epithelial nuclei")):
        ax = axes[0, c]
        for j, (method, color) in enumerate(zip(methods, colors)):
            values = np.array(report["methods"][method]["metrics"])[c]*100
            pos = np.arange(3) + (j-1.5)*.22
            ax.bar(pos, values, .20, color=color, label=names[j])
            for x, y in zip(pos, values):
                ax.text(x, y+.9, f"{y:.1f}", ha="center", fontsize=8)
        ax.set(xticks=[0, 1, 2], xticklabels=["Precision", "Recall", "F1"], title=title, ylim=(0, 85), ylabel="Percent")
    ax = axes[1, 0]
    for j, method in enumerate(methods[1:]):
        change = []
        for g in report["groups"]:
            a, b = [np.array(g["methods"][m]["metrics"])[:, 2].mean() for m in (method, "baseline")]
            change.append(100*(a-b))
        ax.scatter(np.arange(6)+(j-1)*.16, change, color=colors[j+1], s=36)
    ax.axhline(0, color="#59645f", lw=1)
    ax.set(xticks=range(6), xticklabels=[f"{g['seed']}/{g['bank']}" for g in report["groups"]],
           xlabel="Training seed / held-out bank", ylabel="Macro F1 change (percentage points)", title="Every reference-bank transfer fold")
    ax = axes[1, 1]
    bucket_names = ("Correct type", "Wrong target type", "Unmatched, good mask", "No target IoU > 0.5")
    bucket_colors = ("#287c78", "#d39a46", "#768981", "#b86c4b")
    counts = np.array([audit["mean_group_counts"][m] for m in methods]).sum(1) / report["images"]
    left = np.zeros(len(methods))
    for b, color in enumerate(bucket_colors):
        ax.barh(range(4), counts[:, b], left=left, color=color, label=bucket_names[b])
        left += counts[:, b]
    ax.set(yticks=range(4), yticklabels=names, xlabel="Predictions per image, both outputs", title="Post-hoc prediction error decomposition")
    ax.invert_yaxis()
    ax.legend(fontsize=8, loc="upper right", frameon=True, facecolor="white", framealpha=.95)
    for ax in axes.flat:
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", alpha=.13)
        ax.set_axisbelow(True)
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="outside lower center", ncol=4, frameon=False, fontsize=9)
    fig.suptitle("128 new mixed tiles · two seeds × three held-out banks · strict mask IoU > 0.50", fontsize=12)
    path = OUT / "comparison.png"
    fig.savefig(path, dpi=180)
    plt.close(fig)
    write_json(OUT / "figure.json", {name: file_hash(OUT / name) for name in ("results.json", "audit.json", "comparison.png")})


if __name__ == "__main__":
    main()
