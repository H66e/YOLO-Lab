"""Score paired visual-prompt banks on CPU and plot the observed AP differences."""

import argparse
import gzip
import json
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean, median

from pycocotools.coco import COCO

from compare_prompts import CATEGORIES
from evaluate_coco import evaluate, sha256

BANKS = tuple(f"B{i}" for i in range(1, 6))
SPLITS = {"pilot": 128, "confirm": 1_000}
SINGLES = ("single1", "single2", "single3")


def summarize(values):
    return {
        "mean": mean(values),
        "median": median(values),
        "min": min(values),
        "max": max(values),
        "positive_banks": sum(value > 0 for value in values),
    }


def paired_effects(conditions):
    """Subtract the mean of three separately scored singletons from the pooled AP."""
    banks = {}
    for bank in BANKS:
        singles = [conditions[f"{bank}-{name}"] for name in SINGLES]
        pooled = conditions[f"{bank}-pooled"]
        single_ap = [100 * row["metrics"]["AP"] for row in singles]
        pooled_ap = 100 * pooled["metrics"]["AP"]
        per_class_delta = {}
        for name, cat in CATEGORIES.items():
            key = str(cat)
            single_mean = mean(row["per_class_AP"][key] for row in singles)
            per_class_delta[name] = 100 * (pooled["per_class_AP"][key] - single_mean)
        banks[bank] = {
            "single_ap": single_ap,
            "mean_single_ap": mean(single_ap),
            "pooled_ap": pooled_ap,
            "delta": pooled_ap - mean(single_ap),
            "delta_vs_best_single": pooled_ap - max(single_ap),
            "per_class_delta": per_class_delta,
        }
    return {
        "banks": banks,
        "overall": summarize([row["delta"] for row in banks.values()]),
        "vs_best_single": summarize([row["delta_vs_best_single"] for row in banks.values()]),
        "per_class": {
            name: summarize([row["per_class_delta"][name] for row in banks.values()])
            for name in CATEGORIES
        },
    }


def subset_gt(dataset, ids):
    query_ids = set(ids)
    cats = set(CATEGORIES.values())
    gt = COCO()
    gt.dataset = {
        "images": [im for im in dataset["images"] if im["id"] in query_ids],
        "categories": [c for c in dataset["categories"] if c["id"] in cats],
        "annotations": [a for a in dataset["annotations"]
                        if a["image_id"] in query_ids and a["category_id"] in cats],
    }
    gt.createIndex()
    if set(gt.getImgIds()) != query_ids:
        raise ValueError("Unknown query image ID in manifest")
    return gt


def score_condition(gt, ids, path, expected_digest):
    if sha256(path) != expected_digest:
        raise ValueError(f"Prediction SHA-256 differs from the index: {path}")
    with gzip.open(path, "rt") as stream:
        records = json.load(stream)
    if [r["image_id"] for r in records] != ids:
        raise ValueError(f"Query IDs/order differ from the manifest: {path}")
    categories = tuple(CATEGORIES.values())
    rows = defaultdict(list)
    for record in records:
        for index, score, x, y, width, height in record["boxes"]:
            if type(index) is not int or not 0 <= index < len(categories):
                raise ValueError(f"Unknown six-class output index {index} in {path}")
            cat = categories[index]
            rows[cat].append({"category_id": cat, "image_id": record["image_id"],
                              "score": score, "bbox": [x, y, width, height]})
    return {"detections": sum(map(len, rows.values())), **evaluate(gt, rows, ids, "bbox")}


def score(args):
    manifest = json.loads(args.manifest.read_text())
    index = json.loads(args.index.read_text())
    manifest_sha = sha256(args.manifest)
    if manifest_sha != index["manifest_sha256"]:
        raise ValueError("Inference index refers to a different study manifest")
    if manifest["categories"] != CATEGORIES or index["class_indices_in_order"] != list(CATEGORIES):
        raise ValueError("COCO category mapping differs from the inference vocabulary")
    if sha256(args.annotations) != manifest["annotations_sha256"]:
        raise ValueError("COCO annotation digest differs from the manifest")
    if set(manifest["banks"]) != set(BANKS) or set(manifest["queries"]) != set(SPLITS):
        raise ValueError("Expected the five registered banks and two query splits")
    if set(index["predictions"]) != set(SPLITS):
        raise ValueError("Prediction index must cover both query splits")
    dataset = json.loads(args.annotations.read_text())
    result = {"metric_unit": "fraction", "paired_unit": "AP points (0–100 scale)",
              "manifest_sha256": manifest_sha, "inference_sha256": sha256(args.index),
              "splits": {}}
    seen = set()
    for split, size in SPLITS.items():
        ids = [q["id"] for q in manifest["queries"][split]]
        if len(ids) != size or len(set(ids)) != size or seen.intersection(ids):
            raise ValueError(f"Unexpected split size or overlapping query IDs for {split}")
        seen.update(ids)
        gt = subset_gt(dataset, ids)
        positives = [a for a in gt.dataset["annotations"] if not a["iscrowd"]]
        counts = Counter(a["category_id"] for a in positives)
        counts_by_name = {name: counts[cat] for name, cat in CATEGORIES.items()}
        no_target = size - len({a["image_id"] for a in positives})
        if manifest["query_counts"][split] != {"images": size, "images_without_six_class_non_crowd": no_target,
                                               "non_crowd_instances": counts_by_name}:
            raise ValueError(f"Ground-truth counts differ from the registered {split} queries")
        conditions = {}
        expected = ["text"] + [f"{bank}-{mode}" for bank in BANKS for mode in (*SINGLES, "pooled")]
        if set(index["predictions"][split]) != set(expected):
            raise ValueError(f"Missing or unexpected condition names for {split}")
        for condition in expected:
            entry = index["predictions"][split][condition]
            if entry["path"] != f"{split}/{condition}.json.gz" or entry["images"] != size:
                raise ValueError(f"Inconsistent prediction index for {split}/{condition}")
            path = args.predictions / entry["path"]
            conditions[condition] = score_condition(gt, ids, path, entry["sha256"])
            if conditions[condition]["detections"] != entry["boxes"]:
                raise ValueError(f"Detection count differs from the inference index for {path}")
            print(f"{split}/{condition}  bbox AP {100 * conditions[condition]['metrics']['AP']:.4f}",
                  flush=True)
        result["splits"][split] = {
            "queries": size,
            "non_crowd_instances": counts_by_name,
            "queries_without_non_crowd_target": no_target,
            "conditions": conditions,
            "paired": paired_effects(conditions),
        }
    confirm = result["splits"]["confirm"]["paired"]["overall"]
    result["confirmation_rule"] = {
        "minimum_positive_banks": 4,
        "minimum_median_delta_points": 2.0,
        "passed": confirm["positive_banks"] >= 4 and confirm["median"] >= 2.0,
    }
    return result


def plot(result, destination):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, (overall, classes) = plt.subplots(1, 2, figsize=(10, 4.3),
                                           gridspec_kw={"width_ratios": [0.85, 1.2]},
                                           layout="constrained")
    splits = result["splits"]
    # Reconstruct every delta from the separately measured APs, including offline figure replay.
    effects = {split: paired_effects(data["conditions"]) for split, data in splits.items()}
    if any(effect != splits[split]["paired"] for split, effect in effects.items()):
        raise ValueError("Saved paired effects differ from the component APs")
    for split, offset, marker, color in [("pilot", -.09, "o", "#bd5934"), ("confirm", .09, "s", "#155d83")]:
        points = [effects[split]["banks"][bank]["delta"] for bank in BANKS]
        overall.scatter([i + offset for i in range(len(BANKS))], points, color=color, marker=marker,
                        label=f"{split.capitalize()} ({splits[split]['queries']:,} images)", zorder=3)
    overall.set_xticks(range(len(BANKS)), BANKS)
    overall.set_title("Six-class gain by support bank")
    overall.set_ylabel("Pooled AP − mean single AP (points)")
    overall.legend(frameon=False, fontsize=8)

    # Keep all five values visible without implying independent draws or confidence intervals.
    for pos, name in enumerate(CATEGORIES):
        values = [effects["confirm"]["banks"][bank]["per_class_delta"][name] for bank in BANKS]
        classes.vlines(pos, min(values), max(values), color="#9bb8ca", zorder=2)
        classes.scatter([pos + (i - 2) * .053 for i in range(5)], values,
                        s=23, color="#155d83", zorder=3)
    classes.set_xticks(range(len(CATEGORIES)), list(CATEGORIES))
    classes.set_title("Confirmation gain by class (five banks)")
    for ax in (overall, classes):
        ax.axhline(0, linewidth=1, color="#424242")
        ax.grid(axis="y", alpha=.23)
        ax.spines[["top", "right"]].set_visible(False)
        ax.margins(x=.095, y=.15)
    classes.set_ylabel("Paired gain (AP points)")
    destination.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(destination, dpi=165)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--annotations", type=Path)
    parser.add_argument("--manifest", type=Path)
    parser.add_argument("--index", type=Path, help="Inference index with relative archive paths and hashes")
    parser.add_argument("--predictions", type=Path, help="Root directory of raw prediction archives")
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--output", type=Path, help="Write newly scored metrics")
    action.add_argument("--verify", type=Path, help="Recompute and require exact agreement with saved metrics")
    action.add_argument("--plot-saved", type=Path, help="Redraw from saved measured APs without rerunning COCOeval")
    parser.add_argument("--figure", type=Path)
    args = parser.parse_args()
    if args.plot_saved:
        if not args.figure:
            parser.error("--plot-saved requires --figure")
        plot(json.loads(args.plot_saved.read_text()), args.figure)
        return
    if not all((args.annotations, args.manifest, args.index, args.predictions)):
        parser.error("scoring requires --annotations, --manifest, --index and --predictions")
    result = score(args)
    if args.output:
        args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    if args.verify:
        if result != json.loads(args.verify.read_text()):
            raise ValueError(f"Recomputed measurements differ from {args.verify}")
        print("All 42 condition evaluations and their paired summaries match.", flush=True)
    if args.figure:
        plot(result, args.figure)


if __name__ == "__main__":
    main()
