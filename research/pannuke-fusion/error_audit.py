"""Post-hoc audit of mask reuse, same-type merged masks, and one fixed mixed tile."""
import gzip
import json
from collections import Counter

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from pycocotools import mask as coco

from prepare import EVIDENCE, NAMES, TYPES, write_json
from score import match, rle, truth


def cases(base, seed):
    paired = {}
    with gzip.open(base / "predictions" / f"hyperace-{seed}.jsonl.gz", "rt") as f:
        for line in f:
            key, bank, shots, category, objects = json.loads(line)
            if shots == 3:
                paired.setdefault((key, bank), {})[category] = [rle(counts) for _, counts in objects]
    return paired


def audit(base, ids):
    totals = Counter()
    for seed in (17, 31):
        for (key, _), preds in cases(base, seed).items():
            a, b = (preds[c] for c in TYPES)
            overlaps = np.asarray(coco.iou(a, b, [0]*len(b))).reshape(len(a), len(b))
            tp, fp, fn, *_ = match(overlaps, len(a), len(b))
            totals.update(shared=tp, only_inflammatory_prompt=fp, only_epithelial_prompt=fn)
            for c in TYPES:
                pred = preds[c]
                gt = truth(key, c)
                opposite = truth(key, TYPES[1-TYPES.index(c)])
                # iscrowd denominators are detection areas. Reversing the order
                # yields the fraction of each annotated nucleus covered by a prediction.
                covered = np.asarray(coco.iou(gt, pred, [1]*len(pred))).reshape(len(gt), len(pred))
                totals["possible_merges"] += int(((covered > 0.5).sum(0) >= 2).sum())
                overlap = np.asarray(coco.iou(pred, opposite, [0]*len(opposite))).reshape(len(pred), len(opposite))
                totals["predictions_matching_other_type"] += int((overlap > 0.5).any(axis=1).sum())
                totals["predictions"] += len(pred)
    n = totals["shared"] + totals["only_inflammatory_prompt"] + totals["only_epithelial_prompt"]
    return dict(**totals, repeated_tile_bank_pairs=len(ids)*3*2, shared_over_union=totals["shared"]/n if n else None)


def panel(ax, labels, predictions, color):
    canvas = np.full((256, 256, 3), 253, np.uint8)
    for item in predictions:
        mask = coco.decode(item).astype(bool)
        canvas[mask] = color
    for item in labels:
        contours, _ = cv2.findContours(coco.decode(item), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(canvas, contours, -1, (33, 43, 51), 1)
    ax.imshow(canvas, interpolation="nearest")
    ax.set_xticks([])
    ax.set_yticks([])


def main():
    test = [r for r in json.loads((EVIDENCE / "split.json").read_text())["tiles"] if r["fold"] == 3]
    tile = min((r for r in test if min(r["counts"]) > 0), key=lambda r:r["row"])
    fig, axes = plt.subplots(2, 2, figsize=(6, 6.4), layout="constrained")
    output = {"example": tile["id"]}
    for i, (base, rate) in enumerate(((EVIDENCE, "0.001"), (EVIDENCE / "lower-lr", "0.0001"))):
        output[rate] = audit(base, test)
        selected = cases(base, 17)[tile["id"], 0]
        for j, (c, color) in enumerate(zip(TYPES, [(124, 193, 209), (231, 166, 113)])):
            gt = truth(tile["id"], c)
            pred = selected[c]
            panel(axes[i, j], gt, pred, color)
            axes[i, j].set_title(f"{NAMES[j].capitalize()}   GT {len(gt)} / predicted {len(pred)}", fontsize=10)
            if j == 0:
                axes[i, j].set_ylabel("Learning rate " + rate)
    fig.suptitle(f"{tile['id']}    ·    HyperACE    ·    seed 17    ·    reference bank 1", fontsize=11)
    fig.savefig(EVIDENCE / "mixed-tile.png", dpi=150)
    plt.close(fig)
    write_json(EVIDENCE / "error_audit.json", output)


if __name__ == "__main__":
    main()
