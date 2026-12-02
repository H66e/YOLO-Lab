"""Check COCO transfer predictions against the pinned upstream validator on five fixed images."""

import argparse
import gzip
import hashlib
import io
import json
from collections import defaultdict
from contextlib import redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from evaluate_coco import METRICS, evaluate, select_images, sha256
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval
from ultralytics import YOLOE
from ultralytics.data.converter import merge_multi_segment
from ultralytics.models.yolo.segment import SegmentationValidator


def prepare_reference(path, images, source, annotations, gt):
    for name in ("images", "labels", "annotations"):
        (path / name).mkdir()
    (path / "annotations/instances_val2017.json").symlink_to(annotations.resolve())
    listing = []
    category_ids = sorted(gt.getCatIds())
    for im in images:
        name = path / "images" / im["file_name"]
        name.symlink_to((source / im["file_name"]).resolve())
        listing.append(str(name))
        labels = []
        for annotation in gt.imgToAnns[im["id"]]:
            if annotation.get("iscrowd") or not annotation["segmentation"]:
                continue
            segments = annotation["segmentation"]
            points = (
                np.array(segments[0]).reshape(-1, 2)
                if len(segments) == 1
                else np.concatenate(merge_multi_segment(segments))
            )
            xy = (points / [im["width"], im["height"]]).clip(0, 1)
            labels.append(" ".join(map(str, [category_ids.index(annotation["category_id"]), *xy.flatten()])))
        (path / "labels" / name.with_suffix(".txt").name).write_text("\n".join(labels))
    listing_path = path / "val2017.txt"
    listing_path.write_text("\n".join(listing))
    config = path / "config.yaml"
    config.write_text(
        json.dumps(
            {
                "path": str(path),
                "train": str(listing_path),
                "val": str(listing_path),
                "names": [gt.cats[c]["name"] for c in category_ids],
            }
        )
    )
    return config


def run(args):
    manifest = json.loads((args.candidate / "manifest.json").read_text())
    archive = args.candidate / "predictions.jsonl.gz"
    if (
        sha256(archive) != manifest["predictions_sha256"]
        or sha256(args.annotations) != manifest["annotation_sha256"]
        or sha256(args.weights) != manifest["checkpoint_sha256"]
        or manifest["mode"] != "transferred"
    ):
        raise ValueError("Cannot compare runs from different checkpoints, inputs or prediction archives")
    gt = COCO(str(args.annotations))
    images = select_images(gt.dataset["images"], 5)
    ids = {im["id"] for im in images}
    if not ids.issubset(manifest["image_ids"]):
        raise ValueError("Candidate run does not contain the five parity-test images")
    for im in images:
        if sha256(args.images / im["file_name"]) != manifest["image_sha256"][str(im["id"])]:
            raise ValueError(f"JPEG hash differs from inference for image {im['id']}")
    with TemporaryDirectory(prefix="yoloe-coco-") as directory:
        path = Path(directory)
        config = prepare_reference(path, images, args.images, args.annotations, gt)
        model = YOLOE(str(args.weights))
        # The transferred checkpoint already contains a fused COCO head.
        model.val(
            data=str(config),
            batch=1,
            workers=0,
            device=args.device,
            plots=False,
            verbose=False,
            project=str(path),
            name="reference",
            validator=SegmentationValidator,
        )
        ref = defaultdict(list)
        for r in json.loads((path / "reference/predictions.json").read_text()):
            ref[r.pop("image_id")].append(r)
    with gzip.open(archive, "rt") as stream:
        ours = {r["image_id"]: r["detections"] for r in map(json.loads, stream) if r["image_id"] in ids}
    if any(ref[i] != ours[i] for i in ids):
        raise AssertionError("Rounded boxes, scores, category IDs, or lossless mask RLE differ")
    grouped = defaultdict(list)
    for image_id, records in ours.items():
        for record in records:
            grouped[record["category_id"]].append({**record, "image_id": image_id})
    for kind in ("bbox", "segm"):
        chunked = evaluate(gt, grouped, sorted(ids), kind)
        omit = "bbox" if kind == "segm" else "segmentation"
        rows = [{k: v for k, v in p.items() if k != omit} for preds in grouped.values() for p in preds]
        with redirect_stdout(io.StringIO()):
            standard = COCOeval(gt, gt.loadRes(rows), kind)
            standard.params.imgIds = sorted(ids)
            standard.evaluate()
            standard.accumulate()
            standard.summarize()
        if chunked["metrics"] != dict(zip(METRICS, standard.stats)):
            raise AssertionError(f"Grouped and standard COCOeval differ for {kind}")
    canonical = json.dumps(ours, sort_keys=True, separators=(",", ":")).encode()
    report = {
        "ids": sorted(ids),
        "detections": sum(map(len, ours.values())),
        "reference": "pinned upstream SegmentationValidator via YOLOE.val(batch=1)",
        "exact_fields": ["category_id", "bbox", "score", "segmentation"],
        "canonical_predictions_sha256": hashlib.sha256(canonical).hexdigest(),
        "grouped_vs_unpartitioned_cocoeval": "12 bbox and 12 mask metrics match exactly",
    }
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", required=True, type=Path)
    parser.add_argument("--images", required=True, type=Path)
    parser.add_argument("--annotations", required=True, type=Path)
    parser.add_argument("--candidate", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--device", default="0")
    run(parser.parse_args())
