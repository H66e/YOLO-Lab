"""Freeze reference banks and both query lists for the paired visual-prompt experiment."""

import argparse
import json
import random
from collections import Counter
from pathlib import Path

from PIL import Image

from compare_prompts import CATEGORIES, ROOT, dump
from evaluate_coco import sha256
from fetch_assets import ANN_SHA


def split_queries(coco, image_dir):
    pilot = json.loads((ROOT / "artifacts/prompts/manifest.json").read_text())["queries"]
    pilot_ids = {im["id"] for im in pilot}
    remaining = sorted((im for im in coco["images"] if im["id"] not in pilot_ids), key=lambda im: im["id"])
    sample = random.Random(2026).sample(remaining, 1000)
    confirm = [
        {"id": im["id"], "file_name": im["file_name"], "size_wh": [im["width"], im["height"]],
         "sha256": sha256(image_dir / im["file_name"])}
        for im in sorted(sample, key=lambda im: im["id"])
    ]
    if len(pilot_ids) != 128 or any(sha256(image_dir / im["file_name"]) != im["sha256"] for im in pilot):
        raise ValueError("The pilot must match the original 128-image run")
    if {im["sha256"] for im in pilot} & {im["sha256"] for im in confirm}:
        raise ValueError("Pilot and confirmation sets share JPEG content")
    return {"pilot": pilot, "confirm": confirm}


def support_pool(root, coco, queries):
    categories = sorted(coco["categories"], key=lambda cat: cat["id"])
    pools = {name: [] for name in CATEGORIES}
    query_ids = {im["id"] for split in queries.values() for im in split}
    query_hashes = {im["sha256"] for split in queries.values() for im in split}
    images = sorted((root / "images/train2017").glob("*.jpg"), key=lambda path: int(path.stem))
    if len(images) != 128:
        raise ValueError("Expected 128 COCO128 training images")
    for path in images:
        label = root / "labels/train2017" / (path.stem + ".txt")
        largest = {}
        for line in label.read_text().splitlines() if label.exists() else ():
            index, *coords = line.split()
            name = categories[int(index)]["name"]
            if name not in pools:
                continue
            box = list(map(float, coords))
            if len(box) != 4 or not all(0 <= v <= 1 for v in box) or min(box[2:]) <= 0:
                raise ValueError(f"Invalid COCO128 box in {label.name}")
            if name not in largest or box[2] * box[3] > largest[name][2] * largest[name][3]:
                largest[name] = box
        if largest:
            digest = sha256(path)
            if int(path.stem) in query_ids or digest in query_hashes:
                raise ValueError(f"Support/query overlap at {path.name}")
            with Image.open(path) as image:
                size = list(image.size)
            common = {"image_id": int(path.stem), "file_name": path.name, "size_wh": size,
                      "sha256": digest, "label_sha256": sha256(label)}
            for name, box in largest.items():
                pools[name].append({**common, "box_xywh_normalized": box})
    return pools


def draw_banks(pools):
    used = {name: set() for name in CATEGORIES}
    banks = {}
    for seed in range(101, 106):
        rng = random.Random(seed)
        group = {}
        for name in CATEGORIES:
            if len(pools[name]) < 5:
                raise ValueError(f"Need at least five candidate images for {name}")
            while True:
                triplet = rng.sample(pools[name], 3)
                key = tuple(sorted(ref["image_id"] for ref in triplet))
                if key not in used[name]:
                    break
            used[name].add(key)
            group[name] = triplet
        banks[f"B{seed - 100}"] = group
    return banks


def query_counts(coco, queries):
    result = {}
    for name, split in queries.items():
        ids = {im["id"] for im in split}
        positives = [a for a in coco["annotations"] if a["image_id"] in ids
                     and a["category_id"] in CATEGORIES.values() and not a["iscrowd"]]
        counts = Counter(a["category_id"] for a in positives)
        result[name] = {
            "images": len(ids), "images_without_six_class_non_crowd": len(ids - {a["image_id"] for a in positives}),
            "non_crowd_instances": {cat: counts[i] for cat, i in CATEGORIES.items()},
        }
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("annotations", "images", "support", "output"):
        parser.add_argument("--" + flag, type=Path, required=True)
    args = parser.parse_args()
    if sha256(args.annotations) != ANN_SHA:
        raise ValueError("Use the original COCO val2017 instances file")
    coco = json.loads(args.annotations.read_text())
    queries = split_queries(coco, args.images)
    pools = support_pool(args.support, coco, queries)
    result = {
        "annotations_sha256": ANN_SHA, "categories": CATEGORIES, "seeds": {"confirm": 2026, "banks": list(range(101, 106))},
        "support_pool_counts": {cat: len(rows) for cat, rows in pools.items()}, "query_counts": query_counts(coco, queries),
        "queries": queries, "banks": draw_banks(pools),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    if args.output.exists():
        parser.error("choose a new output file to avoid replacing a frozen manifest")
    dump(args.output, result)
    print(sha256(args.output), args.output)
    print(json.dumps(result["query_counts"]))


if __name__ == "__main__":
    main()
