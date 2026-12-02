"""Replay text-prompt LVIS Fixed AP in bounded memory using the pinned LVIS API."""

import argparse
import gzip
import json
import logging
from array import array
from collections import defaultdict
from pathlib import Path

import numpy as np
from evaluate_coco import sha256
from lvis import LVIS, LVISEval, LVISResults

LOG = logging.getLogger(__name__)


def indexed(cls, images, categories, annotations):
    # In-memory views use the upstream indexer. Its file-based constructor also reads a JSON.
    obj = cls.__new__(cls)
    obj.logger = LOG
    obj.dataset = {
        "images": images,
        "categories": categories,
        "annotations": annotations,
    }
    obj._create_index()
    return obj


def official_eval(gt, rows):
    if rows:
        dt = LVISResults(gt, rows, max_dets=-1)
    else:
        dt = indexed(LVISResults, gt.dataset["images"], gt.dataset["categories"], [])
    evaluator = LVISEval(gt, dt, iou_type="bbox")
    evaluator.params.max_dets = -1
    evaluator.run()
    return evaluator


def top_detections(values, category, limit):
    a = np.frombuffer(values, dtype=np.float64).reshape(-1, 6)
    keep = np.argsort(-a[:, 1], kind="stable")[:limit]
    return [
        {
            "image_id": int(a[i, 0]),
            "category_id": category,
            "score": float(a[i, 1]),
            "bbox": a[i, 2:].tolist(),
        }
        for i in keep
    ]


def fixed_ap(dataset, pools, limit=10000):
    """Top-K is applied globally before LVIS considers each image's federated labels."""
    images = {im["id"]: im for im in dataset["images"]}
    gt_by_cat = defaultdict(list)
    neg_images = defaultdict(set)
    for im in images.values():
        for category in im["neg_category_ids"]:
            neg_images[category].add(im["id"])
    for ann in dataset["annotations"]:
        gt_by_cat[ann["category_id"]].append(ann)
    categories = sorted(dataset["categories"], key=lambda c: c["id"])
    precision_parts, recall_parts, class_ap = [], [], {}
    for cat in categories:
        category = cat["id"]
        gt_rows = gt_by_cat[category]
        pos = {ann["image_id"] for ann in gt_rows}
        top = top_detections(pools[category], category, limit)
        # Predictions in unlabelled categories are ignored by LVIS._prepare.
        top = [
            row
            for row in top
            if row["image_id"] in pos or row["image_id"] in neg_images[category]
        ]
        ids = pos | {row["image_id"] for row in top}
        gt = indexed(LVIS, [images[i] for i in sorted(ids)], [cat], gt_rows)
        ev = official_eval(gt, top)
        precision_parts.append(ev.eval["precision"])
        recall_parts.append(ev.eval["recall"])
        class_ap[str(category)] = (
            float(ev.results["AP"]) if ev.results["AP"] >= 0 else None
        )

    combined = LVISEval(
        indexed(LVIS, [], categories, []),
        indexed(LVISResults, [], categories, []),
        "bbox",
    )
    combined.params.max_dets = -1
    combined.freq_groups = combined._prepare_freq_group()
    combined.eval = {
        "precision": np.concatenate(precision_parts, axis=2),
        "recall": np.concatenate(recall_parts, axis=1),
    }
    combined.summarize()
    return dict(combined.results), class_ap


def run(args):
    archive = args.run / "predictions.jsonl.gz"
    meta = json.loads((args.run / "manifest.json").read_bytes())
    if (
        sha256(archive) != meta["predictions_sha256"]
        or sha256(args.annotations) != meta["annotations_sha256"]
    ):
        raise ValueError(
            "Prediction or annotation checksum differs from recorded inference"
        )
    data = json.loads(args.annotations.read_bytes())
    for ann in data["annotations"]:
        ann.pop("segmentation", None)
    pools = defaultdict(lambda: array("d"))
    sample_ids = set(meta["ordered_ids"][:8])
    sample_pools = defaultdict(lambda: array("d"))
    seen = []
    with gzip.open(archive, "rt") as f:
        for line in f:
            img_id, rows = json.loads(line)
            seen.append(img_id)
            for category, score, x, y, w, h in rows:
                if not (
                    1 <= category <= 1203 and 0 <= score <= 1 and w >= 0 and h >= 0
                ):
                    raise ValueError("Malformed LVIS prediction")
                row = (img_id, score, x, y, w, h)
                pools[category].extend(row)
                if img_id in sample_ids:
                    sample_pools[category].extend(row)
    counts = {c["id"]: len(pools[c["id"]]) // 6 for c in data["categories"]}
    if seen != meta["ordered_ids"] or sum(counts.values()) != meta["detections"]:
        raise ValueError("Unexpected number or order of images or predictions")

    # Direct reference calculation on the same eight images, with a tight cap to exercise ranking.
    records = [ann for ann in data["annotations"] if ann["image_id"] in sample_ids]
    classes = {ann["category_id"] for ann in records}
    cats = sorted(
        (c for c in data["categories"] if c["id"] in classes), key=lambda c: c["id"]
    )
    subset = {
        "images": [im for im in data["images"] if im["id"] in sample_ids],
        "categories": cats,
        "annotations": records,
    }
    grouped, _ = fixed_ap(subset, sample_pools, limit=20)
    gt = indexed(LVIS, subset["images"], cats, records)
    rows = [
        row for c in cats for row in top_detections(sample_pools[c["id"]], c["id"], 20)
    ]
    reference = official_eval(gt, rows)
    residual = max(abs(grouped[k] - v) for k, v in reference.results.items())
    if residual > 1e-12:
        raise ValueError(
            f"Partitioned evaluator disagrees with the direct LVIS reference: {residual}"
        )
    metrics, class_ap = fixed_ap(data, pools)
    result = {
        "unit": "fraction",
        "images": len(seen),
        "gt_instances": len(data["annotations"]),
        "class_count": len(counts),
        "classes_with_positive_gt": sum(v is not None for v in class_ap.values()),
        "detections_before_global_cap": sum(counts.values()),
        "detections_after_global_cap": sum(min(v, 10000) for v in counts.values()),
        "metrics": metrics,
        "per_class_AP": class_ap,
        "reference_check": {
            "images": sorted(sample_ids),
            "classes": len(cats),
            "max_per_class": 20,
            "max_absolute_metric_difference": float(residual),
        },
        "predictions_sha256": meta["predictions_sha256"],
    }
    if args.verify and result != json.loads(args.verify.read_bytes()):
        raise ValueError("Replay differs from published metrics")
    if args.output:
        args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--annotations", type=Path, default=Path("data/lvis_minival.json"))
    p.add_argument("--run", type=Path, default=Path("artifacts/lvis-text4809"))
    p.add_argument("--output", type=Path)
    p.add_argument("--verify", type=Path)
    logging.getLogger("lvis.results").setLevel(logging.ERROR)
    logging.getLogger("lvis.eval").setLevel(logging.ERROR)
    run(p.parse_args())
