"""Plot Stage B and D reported probability-margin AUROC contrasts."""
import json
from hashlib import file_digest

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from prepare import EVIDENCE, write_json

OUT = EVIDENCE / "prompt-conditioning"


def main():
    stages = ["b", "d"]
    sources = [OUT / f"stage-{stage}/results.json" for stage in stages]
    reports = [json.loads(path.read_text()) for path in sources]
    names = ["B  Add prompt bias to YOLOE head", "D  Unfreeze last neck block and SAVPE"]
    points, intervals = [], []
    for report in reports:
        contrast = next(iter(report["contrasts"].values()))
        points.append(contrast["delta"][0] * 100)
        intervals.append(np.asarray(contrast["ci95"][0]) * 100)
    errors = np.abs(np.asarray(intervals).T - points)
    fig, ax = plt.subplots(figsize=(8, 2.9), layout="constrained")
    ax.errorbar(points, [1, 0], xerr=errors, fmt="o", capsize=4, color="#0b7175")
    ax.axvline(0, color="#555555", linestyle=":")
    ax.axvline(1, color="#bb6549", linestyle="--", label="Stage B threshold")
    ax.set(yticks=[1, 0], yticklabels=names, ylim=(-.55, 1.55),
           xlabel="Paired within-tile AUROC change (percentage points)",
           title="PanNuke development set: 128 reused fold-2 tiles")
    ax.legend(frameon=False, loc="lower right")
    ax.spines[["right", "top"]].set_visible(False)
    path = OUT / "stage-contrasts.png"
    fig.savefig(path, dpi=180)
    plt.close(fig)
    hashes = {}
    for file in [*sources, path]:
        with file.open("rb") as stream:
            hashes[str(file.relative_to(OUT))] = file_digest(stream, "sha256").hexdigest()
    write_json(OUT / "figure.json", hashes)


if __name__ == "__main__":
    main()
