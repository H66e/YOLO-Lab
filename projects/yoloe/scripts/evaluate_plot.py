"""Plot COCO validation AP by object size, using only archived COCOeval measurements."""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from evaluate_coco import sha256


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--run", required=True, type=Path, help="COCO transfer run, with metrics.json and metrics128.json"
    )
    parser.add_argument(
        "--output", required=True, type=Path, help="PNG path; a sibling provenance JSON is also written"
    )
    args = parser.parse_args()
    full_path = args.run / "metrics.json"
    subset_path = args.run / "metrics128.json"
    full, subset = [json.loads(path.read_text()) for path in (full_path, subset_path)]
    if (full["images"], subset["images"]) != (5000, 128) or full["predictions_sha256"] != subset[
        "predictions_sha256"
    ]:
        raise ValueError("Expected full and subset measurements from the same prediction archive")

    areas = ["all", "small", "medium", "large"]
    keys = ["AP", "AP_small", "AP_medium", "AP_large"]
    fig, axes = plt.subplots(1, 2, figsize=(8.0, 3.5), sharey=True, layout="constrained")
    x = np.arange(len(areas))
    for ax, kind, label in zip(axes, ("bbox", "segm"), ("Boxes", "Masks")):
        for data, shift, color in [(full, -0.18, "#205384"), (subset, 0.18, "#d58735")]:
            values = [100 * data[kind]["metrics"][key] for key in keys]
            bars = ax.bar(x + shift, values, width=0.34, color=color, label=f"{data['images']:,} images")
            ax.bar_label(bars, fmt="%.1f", fontsize=7, padding=2)
        ax.set_title(label, loc="left", fontsize=11, weight="bold")
        ax.set_xticks(x, areas)
        ax.set_ylim(0, max(70, ax.get_ylim()[1]))
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", alpha=0.18)
        ax.set_axisbelow(True)
    axes[0].set_ylabel("COCO AP (0–100)")
    axes[0].legend(frameon=False, fontsize=8, loc="upper left")
    fig.suptitle("YOLOE-v8-S · COCO-transferred checkpoint", fontsize=12)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output, dpi=160, metadata={"Software": f"Matplotlib {matplotlib.__version__}"})
    plt.close(fig)
    provenance = {
        "script": Path(__file__).name,
        "script_sha256": sha256(Path(__file__)),
        "matplotlib": matplotlib.__version__,
        "inputs": {p.name: sha256(p) for p in (full_path, subset_path)},
        "figure": args.output.name,
        "figure_sha256": sha256(args.output),
    }
    args.output.with_suffix(".json").write_text(json.dumps(provenance, indent=2) + "\n")


if __name__ == "__main__":
    main()
