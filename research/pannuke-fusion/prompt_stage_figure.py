"""Plot the reported probability-margin AUROC contrasts."""
import argparse
import json
from hashlib import file_digest

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from prepare import EVIDENCE, write_json

OUT = EVIDENCE / "prompt-conditioning"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage-c", action="store_true")
    stage_c = parser.parse_args().stage_c
    sources = [OUT / "stage-c/results.json"] if stage_c else [OUT / f"stage-{s}/results.json" for s in ("b", "d")]
    reports = [json.loads(path.read_text()) for path in sources]
    if stage_c:
        contrast_keys = ("film_minus_head", "hyperace+film_minus_head", "hyperace+film+bias_minus_head")
        contrasts = [reports[0]["contrasts"][key] for key in contrast_keys]
        names = ["FiLM minus head", "HyperACE + FiLM minus head", "HyperACE + FiLM + bias minus head"]
        title = "Stage C · fold-2 development · FiLM disabled at inference"
        cutoff, gate_label = 3, "Stage C threshold"
        destination = OUT / "stage-c"
    else:
        contrasts = [next(iter(report["contrasts"].values())) for report in reports]
        names = ["B  Add prompt bias to YOLOE head", "D  Unfreeze last neck block and SAVPE"]
        title = "PanNuke development set: 128 reused fold-2 tiles"
        cutoff, gate_label = 1, "Stage B threshold"
        destination = OUT
    points, intervals = [], []
    for contrast in contrasts:
        points.append(contrast["delta"][0] * 100)
        intervals.append(np.asarray(contrast["ci95"][0]) * 100)
    errors = np.abs(np.asarray(intervals).T - points)
    fig, ax = plt.subplots(figsize=(8, 2.9), layout="constrained")
    positions = np.arange(len(names))[::-1]
    ax.errorbar(points, positions, xerr=errors, fmt="o", capsize=4, color="#0b7175")
    ax.axvline(0, color="#555555", linestyle=":")
    ax.axvline(cutoff, color="#bb6549", linestyle="--", label=gate_label)
    ax.set(yticks=positions, yticklabels=names, ylim=(-.55, len(names)-.45),
           xlabel="Paired within-tile AUROC change (percentage points)",
           title=title)
    ax.legend(frameon=False, loc="lower right")
    ax.spines[["right", "top"]].set_visible(False)
    path = destination / "stage-contrasts.png"
    fig.savefig(path, dpi=180)
    plt.close(fig)
    hashes = {}
    for file in [*sources, path]:
        with file.open("rb") as stream:
            hashes[str(file.relative_to(OUT))] = file_digest(stream, "sha256").hexdigest()
    write_json(destination / "figure.json", hashes)


if __name__ == "__main__":
    main()
