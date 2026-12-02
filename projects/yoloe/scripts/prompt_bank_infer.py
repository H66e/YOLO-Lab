"""Run fixed six-class visual reference banks on two held-apart COCO query lists."""

import argparse
import fcntl
from contextlib import chdir
from datetime import datetime, timezone
import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

from compare_prompts import (
    CATEGORIES, ROOT, UPSTREAM, archive_predictions, dump, encode_reference_box, predict,
)
from evaluate_coco import sha256
from fetch_assets import ASSETS


def timestamp():
    return datetime.now(timezone.utc).isoformat()


def verify_digest(path, expected):
    actual = sha256(path)
    if actual != expected:
        raise ValueError(f"SHA-256 differs for {path}: expected {expected}, got {actual}")
    return actual


def conditions(model, manifest, support, letterbox, device):
    import torch
    from ultralytics.models.yolo.yoloe.predict_vp import YOLOEVPSegPredictor

    transform = YOLOEVPSegPredictor(overrides={"verbose": False, "save": False})
    embeddings = {"text": model.get_text_pe(list(CATEGORIES))}
    cache = {}
    for bank, classes in manifest["banks"].items():
        columns = [[], [], []]
        pooled = []
        for name in CATEGORIES:
            refs = classes[name]
            if len(refs) != 3 or len({r["image_id"] for r in refs}) != 3:
                raise ValueError(f"Expected three distinct reference images for {bank}/{name}")
            vectors = []
            for column, ref in zip(columns, refs):
                key = (name, ref["image_id"])
                if key not in cache:
                    path = support / "images/train2017" / ref["file_name"]
                    label = support / "labels/train2017" / path.with_suffix(".txt").name
                    verify_digest(path, ref["sha256"])
                    verify_digest(label, ref["label_sha256"])
                    vector, _ = encode_reference_box(model, transform, path, ref, letterbox, device)
                    cache[key] = (ref, vector)
                previous, vector = cache[key]
                if previous != ref:
                    raise ValueError(f"Inconsistent reference metadata for {key}")
                vectors.append(vector)
                column.append(vector)
            pooled.append(torch.nn.functional.normalize(torch.stack(vectors).mean(0), dim=-1))
        for i, column in enumerate(columns, start=1):
            embeddings[f"{bank}-single{i}"] = torch.cat(column, dim=1)
        embeddings[f"{bank}-pooled"] = torch.cat(pooled, dim=1)
    return embeddings


def save_index(path, data):
    with TemporaryDirectory(dir=path.parent) as tmp:
        intermediate = Path(tmp) / path.name
        dump(intermediate, data)
        intermediate.replace(path)


def run(args, out):
    import cv2
    import torch
    import ultralytics
    from ultralytics import YOLOE
    from ultralytics.data.augment import LetterBox

    digest = verify_digest(args.manifest, args.manifest_sha256)
    manifest = json.loads(args.manifest.read_text())
    if not Path(ultralytics.__file__).resolve().is_relative_to(UPSTREAM):
        raise RuntimeError("Install the pinned THU-MIG/yoloe submodule in the project environment")
    cv2.setNumThreads(1)
    torch.set_num_threads(2)

    weights = {}
    for asset in ("model", "encoder"):
        path, _, expected = ASSETS[asset]
        filename = Path(path).name
        weights[filename] = verify_digest(args.weights / filename, expected)
    scripts = [Path(__file__), Path(__file__).with_name("compare_prompts.py")]
    identity = {
        "manifest_sha256": digest,
        "upstream": subprocess.check_output(["git", "-C", UPSTREAM, "rev-parse", "HEAD"], text=True).strip(),
        "scripts_sha256": {p.name: sha256(p) for p in scripts},
        "weight_sha256": weights,
        "torch": str(torch.__version__),
        "cuda": torch.version.cuda,
        "device": torch.cuda.get_device_name(args.device) if args.device.startswith("cuda") else args.device,
        "class_indices_in_order": list(CATEGORIES),
        "protocol": {"imgsz": 640, "batch": 1, "precision": "fp32", "conf": .001,
                     "nms_iou": .7, "max_det": 300, "multi_label": False, "rect": False},
    }
    index_path = out / "inference.json"
    if args.resume:
        index = json.loads(index_path.read_text())
        if any(index.get(k) != v for k, v in identity.items()):
            raise ValueError("Run identity changed; use a fresh directory")
    else:
        index = {**identity, "started_utc": timestamp(),
                 "predictions": {split: {} for split in manifest["queries"]}}
        save_index(index_path, index)
    letterbox = LetterBox((640, 640), auto=False, stride=32)
    names = list(CATEGORIES)
    with torch.inference_mode(), chdir(args.weights):
        model = YOLOE("yoloe-v8s-seg.pt").to(args.device).eval()
        embeddings = conditions(model, manifest, args.support, letterbox, args.device)
        for split, images in manifest["queries"].items():
            directory = out / split
            directory.mkdir(exist_ok=True)
            for condition, embedding in embeddings.items():
                path = directory / (condition + ".json.gz")
                completed = index["predictions"][split].get(condition)
                if completed:
                    verify_digest(path, completed["sha256"])
                    continue
                print(f"Predicting {split}/{condition}, {len(images)} queries", flush=True)
                started = timestamp()
                model.set_classes(names, embedding)
                records = predict(model, names, images, args.images, letterbox, args.device)
                with TemporaryDirectory(dir=directory) as tmp:
                    prediction_hash = archive_predictions(Path(tmp), condition, records)
                    (Path(tmp) / path.name).replace(path)
                index["predictions"][split][condition] = {
                    "path": str(path.relative_to(out)), "sha256": prediction_hash,
                    "images": len(records), "boxes": sum(len(row["boxes"]) for row in records),
                    "started_utc": started, "finished_utc": timestamp(),
                }
                save_index(index_path, index)
    if "finished_utc" not in index:
        index["finished_utc"] = timestamp()
        save_index(index_path, index)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--manifest-sha256", required=True, help="Digest recorded when freezing the design")
    parser.add_argument("--images", type=Path, required=True, help="Official COCO val2017 JPEG directory")
    parser.add_argument("--support", type=Path, required=True, help="Extracted COCO128 detection directory")
    parser.add_argument("--weights", type=Path, default=ROOT / "weights")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--out", type=Path, required=True, help="New output directory (unless resuming)")
    parser.add_argument("--resume", action="store_true", help="Verify and reuse completed split/condition archives")
    args = parser.parse_args()
    args.weights, args.support, args.images = (p.resolve() for p in (args.weights, args.support, args.images))
    out = args.out.resolve()
    if not args.resume:
        out.mkdir(parents=True, exist_ok=False)
    with (out / ".writer.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run(args, out)
