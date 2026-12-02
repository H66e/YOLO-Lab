"""Render the registered case and per-bank recall changes from the archived masks."""
import json

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from pycocotools import mask as coco

from prepare import NAMES, TYPES
from score import rle
from switch_score import load_inputs, matched_masks, rows
from switch_study import OUT

COLORS = ("#16758a", "#b55324")


def effect_chart():
    audit = json.loads((OUT / "equal_counts.json").read_text())
    summary = json.loads((OUT / "results.json").read_text())["estimates"]["unseen_hyperace_3"]
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.4), sharex=True, sharey=True, layout="constrained")
    for ax, values, title in zip(axes, (audit["original_gain_by_bank"], audit["equal_count_gain_by_bank"]),
                                 ("Frozen confidence threshold", "Equal mask counts per prompt")):
        for c, offset in enumerate((0.12, -0.12)):
            delta = 100*np.array(values)[:, c]
            ax.barh(np.arange(3)+offset, delta, color=COLORS[c], height=0.21, label=NAMES[c].capitalize())
            for i, v in enumerate(delta):
                ax.text(v + (0.7 if v >= 0 else -0.7), i+offset, f"{v:+.1f}", va="center",
                        ha="left" if v >= 0 else "right", fontsize=8)
        ax.axvline(0, color="0.3", linewidth=0.8)
        ax.set(title=title, yticks=np.arange(3), yticklabels=["Bank 1", "Bank 2", "Bank 3"],
               xlim=(-37, 32), xlabel="Own minus opposite recall (pp)")
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.tick_params(axis="y", length=0)
    axes[0].invert_yaxis()
    axes[1].legend(loc="lower right", frameon=False, fontsize=8)
    fig.suptitle("Three unseen references per type  ·  HyperACE  ·  mean of two seeds")
    assert np.allclose(audit["original_gain_by_bank"], summary["recall_gain_by_bank"])
    fig.savefig(OUT / "bank-effects.png", dpi=170)
    plt.close(fig)


def mask_panel():
    ground, _ = load_inputs()
    key = next(iter(ground))
    labels, gt = ground[key]
    prompts = {c: [rle(m) for _, m in objects] for tile, b, s, c, objects in rows(OUT / "unseen/hyperace-17.jsonl.gz")
               if (tile, b, s) == (key, 0, 3)}
    fig, axes = plt.subplots(1, 3, figsize=(9.5, 3.9), layout="constrained")
    output = {}
    for i, ax in enumerate(axes):
        canvas = np.full((256, 256, 3), 250, np.uint8)
        pred = [] if i == 0 else prompts[TYPES[i-1]]
        for mask in pred:
            canvas[coco.decode(mask).astype(bool)] = (147, 153, 158)
        for c, item in zip(labels, gt):
            contours, _ = cv2.findContours(coco.decode(item), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            cv2.drawContours(canvas, contours, -1, ((22,117,138), (181,83,36))[c], 1)
        ax.imshow(canvas, interpolation="nearest")
        ax.set_xticks([])
        ax.set_yticks([])
        if i:
            hits = matched_masks(pred, gt) > 0
            counts = np.bincount(labels[hits], minlength=2).tolist()
            output[NAMES[i-1]] = dict(predictions=len(pred), inflammatory_matches=counts[0], epithelial_matches=counts[1])
            ax.set_title(f"{NAMES[i-1].capitalize()} reference\n{len(pred)} predicted masks", fontsize=10)
        else:
            n = np.bincount(labels, minlength=2)
            ax.set_title(f"Ground truth\n{n[0]} inflammatory / {n[1]} epithelial", fontsize=10)
    fig.suptitle(f"Tile {key}  ·  HyperACE seed 17  ·  unseen bank 1")
    fig.supxlabel("Teal outline = inflammatory     Orange outline = epithelial     Gray fill = predicted", fontsize=9)
    fig.savefig(OUT / "mixed-case.png", dpi=160)
    plt.close(fig)
    return key, output


if __name__ == "__main__":
    effect_chart()
    print(*mask_panel())
