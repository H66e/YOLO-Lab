"""Score archived per-image detections using COCOeval, without Torch or a GPU."""

import argparse
import gzip
import hashlib
import io
import json
import random
from collections import defaultdict
from contextlib import ExitStack, redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval

METRICS = (
    "AP",
    "AP50",
    "AP75",
    "AP_small",
    "AP_medium",
    "AP_large",
    "AR1",
    "AR10",
    "AR100",
    "AR_small",
    "AR_medium",
    "AR_large",
)


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def select_images(images, count):
    ordered = sorted(images, key=lambda item: item["id"])
    if count == 0:
        return ordered
    if not 1 <= count <= len(ordered):
        raise ValueError(f"count must be between 1 and {len(ordered)}, or 0 for all")
    return sorted(random.Random(42).sample(ordered, count), key=lambda item: item["id"])


def partition_predictions(path, images, category_ids, directory):
    """Stream images into one compressed file per category to bound RAM on full COCO."""
    by_category = {i: directory / f"{i}.jsonl.gz" for i in category_ids}
    count = 0
    seen = set()
    with ExitStack() as stack, gzip.open(path, "rt", encoding="utf-8") as stream:
        outputs = {
            i: stack.enter_context(gzip.open(p, "wt", compresslevel=1)) for i, p in by_category.items()
        }
        for line in stream:
            record = json.loads(line)
            image_id = record["image_id"]
            if image_id in seen:
                raise ValueError(f"Duplicate prediction record for image {image_id}")
            seen.add(image_id)
            if image_id not in images:
                continue
            shape = [images[image_id]["height"], images[image_id]["width"]]
            for pred in record["detections"]:
                if pred["category_id"] not in category_ids or pred["segmentation"]["size"] != shape:
                    raise ValueError(f"Unexpected class ID or mask dimensions in image {image_id}")
                pred["image_id"] = image_id
                outputs[pred["category_id"]].write(json.dumps(pred, separators=(",", ":")) + "\n")
                count += 1
    if not images.keys() <= seen:
        raise ValueError(f"Missing predictions for {len(images.keys() - seen)} images")
    return by_category, count


def group_records(source):
    if isinstance(source, Path):
        with gzip.open(source, "rt") as stream:
            yield from map(json.loads, stream)
    else:
        yield from source


def evaluate(ground_truth, by_category, image_ids, kind):
    """Evaluate in category groups; concat official tensors before summarizing across categories."""
    groups = sorted(ground_truth.getCatIds())
    gathered = defaultdict(list)
    per_class = {}
    prediction_key = "bbox" if kind == "bbox" else "segmentation"
    for at in range(0, len(groups), 8):
        categories = groups[at : at + 8]
        # COCO.loadRes chooses its area rule from the presence of 'bbox'. For segm pass RLE only.
        rows = [
            {key: prediction[key] for key in ("image_id", "category_id", "score", prediction_key)}
            for cat_id in categories
            for prediction in group_records(by_category[cat_id])
        ]
        with redirect_stdout(io.StringIO()):
            if rows:
                detections = ground_truth.loadRes(rows)
            else:
                detections = COCO()
                detections.dataset = {**ground_truth.dataset, "annotations": []}
                detections.createIndex()
            evaluator = COCOeval(ground_truth, detections, kind)
            evaluator.params.catIds = categories
            evaluator.params.imgIds = image_ids
            evaluator.evaluate()
            evaluator.accumulate()
        # Format: precision/scores [IoU, recall, category, area, maxDet], recall [IoU, category, area, maxDet].
        for key in ("precision", "recall"):
            gathered[key].append(evaluator.eval[key])
        for index, cat_id in enumerate(categories):
            array = evaluator.eval["precision"][:, :, index, 0, -1]
            values = array[array > -1]
            per_class[str(cat_id)] = float(values.mean()) if values.size else None

    combined = COCOeval(ground_truth, None, kind)
    combined.params.imgIds = image_ids
    combined.params.catIds = groups
    combined.eval = {
        key: np.concatenate(arrays, axis=1 if key == "recall" else 2) for key, arrays in gathered.items()
    }
    with redirect_stdout(io.StringIO()):
        combined.summarize()
    return {"metrics": dict(zip(METRICS, map(float, combined.stats))), "per_class_AP": per_class}


def score(args):
    prediction_file = args.run / "predictions.jsonl.gz"
    manifest = json.loads((args.run / "manifest.json").read_text())
    if (
        sha256(prediction_file) != manifest["predictions_sha256"]
        or sha256(args.annotations) != manifest["annotation_sha256"]
    ):
        raise ValueError("Prediction archive or annotation SHA-256 differs from the inference manifest")
    gt = COCO(str(args.annotations))
    selected = (
        select_images(gt.dataset["images"], args.count)
        if args.count is not None
        else [gt.imgs[i] for i in manifest["image_ids"]]
    )
    images = {im["id"]: im for im in selected}
    if not images.keys() <= set(manifest["image_ids"]):
        raise ValueError("Requested images fall outside this inference run")
    result = {
        "dataset": manifest.get("dataset", "COCO val2017"),
        "images": len(images),
        "image_ids": list(images),
        "unit": "fraction (0–1)",
        "annotation_sha256": manifest["annotation_sha256"],
        "predictions_sha256": manifest["predictions_sha256"],
    }
    with TemporaryDirectory(prefix="yoloe-coco-scores-") as scratch:
        predictions, result["detections"] = partition_predictions(
            prediction_file, images, set(gt.getCatIds()), Path(scratch)
        )
        for kind in ("bbox", "segm"):
            result[kind] = evaluate(gt, predictions, sorted(images), kind)
            print(kind, result[kind]["metrics"], flush=True)
    if args.verify:
        expected = json.loads(args.verify.read_text())
        if expected != result:
            raise ValueError(f"Replay differs from {args.verify}")
        print(f"Replay matches all metrics and per-category AP for {len(images)} images.")
    if args.output:
        args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--annotations", required=True, type=Path)
    parser.add_argument(
        "--run", required=True, type=Path, help="directory holding predictions.jsonl.gz and manifest.json"
    )
    parser.add_argument("--count", type=int, help="fixed seed-42 subset; default is all images in this run")
    parser.add_argument("--output", type=Path, help="write metrics to this JSON file")
    parser.add_argument("--verify", type=Path, help="compare freshly evaluated metrics with saved metrics")
    score(parser.parse_args())
