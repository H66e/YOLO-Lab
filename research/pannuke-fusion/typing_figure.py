"""Plot measured conditional type accuracy on the frozen baseline proposals."""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from prepare import file_hash, write_json
from typing_study import OUT


def main():
    result = json.loads((OUT / "results.json").read_text())
    verification = json.loads((OUT / "verification.json").read_text())
    assert verification["results_sha256"] == file_hash(OUT / "results.json")
    report = result["parts"]["audit"]
    fig, axes = plt.subplots(1, 2, figsize=(10.6, 4.3), layout="constrained")
    methods = ("zero", "offset")
    labels = ("Zero-offset type control", "One fitted type offset")
    colors = ("#7a8f87", "#237d79")
    for j, (method, label, color) in enumerate(zip(methods, labels, colors)):
        stat = report["methods"][method]
        values = 100*np.array(stat["type_recall"] + [stat["balanced_accuracy"]])
        x = np.arange(3)+(j-.5)*.31
        axes[0].bar(x, values, .29, color=color, label=label)
        for a, b in zip(x, values):
            axes[0].text(a, b+1.2, f"{b:.1f}", ha="center", fontsize=9)
    axes[0].set(xticks=range(3), xticklabels=["Inflammatory\ntype recall", "Epithelial\ntype recall", "Balanced\naccuracy"],
                ylim=(0, 105), ylabel="Percent of geometrically matched targets", title="Conditional typing, six-group mean")
    for g, group in enumerate(report["groups"]):
        values = [100*group["methods"][m]["balanced_accuracy"] for m in methods]
        axes[1].plot([g-.12, g+.12], values, color="#bac9c3", lw=2, zorder=1)
        for j, color in enumerate(colors):
            axes[1].scatter(g+(j-.5)*.24, values[j], color=color, s=44, zorder=2)
    axes[1].axhline(50, color="#697b73", lw=.8, ls="--")
    axes[1].set(xticks=range(6), xticklabels=[f"{g['seed']}/{g['bank']}" for g in report["groups"]],
                ylim=(0, 105), ylabel="Conditional balanced accuracy (%)", xlabel="Training seed / held-out reference bank",
                title="Each reference-bank transfer fold")
    for ax in axes:
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", alpha=.13)
        ax.set_axisbelow(True)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="outside lower center", ncol=2, frameon=False)
    fig.suptitle("128 reused images · fixed proposals, masks and NMS · one type-decision change", fontsize=11)
    fig.savefig(OUT / "type-comparison.png", dpi=180)
    plt.close(fig)
    write_json(OUT / "figure.json", {name: file_hash(OUT / name) for name in
               ("results.json", "verification.json", "type-comparison.png")})


if __name__ == "__main__":
    main()
