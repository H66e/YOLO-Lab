"""Validate paired image timings and replot the published latency figure on CPU."""
import argparse
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def stats(samples):
    ms = np.array([row["elapsed_ns"] for row in samples]) / 1e6
    if not (np.isfinite(ms) & (ms > 0)).all():
        raise ValueError("Detected an invalid latency sample.")
    return {
        "sample_count": len(ms), "p50_ms": float(np.median(ms)),
        "p95_ms": float(np.percentile(ms, 95)), "serial_images_per_s": 1000 / float(ms.mean()),
    }


def summarize(run, timings, quality):
    ids = {int(key) for key in run["images"]}
    if len(ids) != 64 or {row["image_id"] for row in quality} != ids or len(quality) != 64:
        raise ValueError("Invalid quality set for the registered protocol.")
    if len(timings) != 64 * 6 * 2 * 2:
        raise ValueError("Incomplete timings.")
    summary = {}
    for boundary in ("network", "end_to_end"):
        samples = [r for r in timings if r["boundary"] == boundary]
        pooled = {}
        medians = {}
        sequences = {}
        for backend in ("cached", "folded"):
            rows = [r for r in samples if r["backend"] == backend]
            pooled[backend] = stats(rows)
            medians[backend] = []
            sequences[backend] = []
            positions = []
            for round_id in range(1, 7):
                activity = [r for r in rows if r["round"] == round_id]
                image_order = [r["image_id"] for r in activity]
                if set(image_order) != ids or len(image_order) != len(ids):
                    raise ValueError(f"Invalid image set in {boundary}/{backend}/{round_id}")
                position = {r["position"] for r in activity}
                if len(position) != 1:
                    raise ValueError("A backend changed position within one round.")
                positions.append(position.pop())
                sequences[backend].append((image_order, positions[-1]))
                medians[backend].append(stats(activity)["p50_ms"])
            if sorted(positions) != [0, 0, 0, 1, 1, 1]:
                raise ValueError("Unbalanced backend order.")
        for (order_a, pos_a), (order_b, pos_b) in zip(sequences["cached"], sequences["folded"]):
            if order_a != order_b or pos_a == pos_b:
                raise ValueError("Unpaired backend measurement.")
        savings = [100 * (a - b) / a for a, b in zip(medians["cached"], medians["folded"])]
        summary[boundary] = {
            "pooled": pooled, "round_medians_ms": medians, "paired_reductions_pct": savings,
            "median_paired_reduction_pct": float(np.median(savings)), "faster_rounds": sum(v > 0 for v in savings),
        }
    summary["quality"] = {
        "images_passed": sum(r["passed"] for r in quality),
        "total_images": len(quality), "matched_instances": sum(r["matched"] for r in quality),
        "count_match_images": sum(r["class_counts_match"] for r in quality),
        "min_box_iou": min(r["min_box_iou"] for r in quality), "min_mask_iou": min(r["min_mask_iou"] for r in quality),
        "max_score_error": max(r["max_score_error"] for r in quality),
        "max_abs_raw_error": {
            field: max(r["raw_max_abs"][field] for r in quality) for field in quality[0]["raw_max_abs"]
        },
    }
    summary["registered_end_to_end_success"] = (
        summary["quality"]["images_passed"] == 64 and summary["end_to_end"]["faster_rounds"] == 6
        and summary["end_to_end"]["median_paired_reduction_pct"] >= 5
    )
    return summary


def plot(summary, output):
    fig, axes = plt.subplots(1, 2, figsize=(8.4, 3.6), layout="constrained")
    for ax, boundary, title in zip(axes, ("network", "end_to_end"), ("Network forward", "JPEG to CPU boxes and masks")):
        medians = summary[boundary]["round_medians_ms"]
        ax.plot(range(1, 7), medians["cached"], "o-", label="Cached embeddings", color="#226787")
        ax.plot(range(1, 7), medians["folded"], "s--", label="Folded head", color="#b65b27")
        ax.set(xlabel="Paired round", ylabel="Median latency per image (ms)", title=title, xticks=range(1, 7))
        ax.grid(axis="y", color="#dddddd")
        ax.legend(fontsize=8)
    fig.savefig(output, dpi=170)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="Directory containing run.json, timings.json, quality.json")
    parser.add_argument("--out", type=Path, required=True, help="Directory for summary.json and latency.png")
    args = parser.parse_args()

    def read(name):
        return json.loads((args.source / name).read_text())

    run = read("run.json")
    for name in ("timings", "quality"):
        with (args.source / f"{name}.json").open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != run[f"{name}_sha256"]:
                raise ValueError(f"{name}.json differs from its recorded SHA-256")
    summary = summarize(run, read("timings.json"), read("quality.json"))
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    plot(summary, args.out / "latency.png")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
