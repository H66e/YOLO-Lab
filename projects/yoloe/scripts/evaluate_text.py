"""Run the open-text or COCO-transferred YOLOE checkpoint on official COCO validation JPEGs."""

import argparse
import gzip
import hashlib
import json
import math
import subprocess
from collections import Counter
from contextlib import chdir
from datetime import UTC, datetime
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import numpy as np
import torch
import ultralytics
from evaluate_coco import select_images, sha256
from pycocotools import mask as mask_api
from ultralytics import YOLOE
from ultralytics.data.augment import LetterBox
from ultralytics.utils import ops

ROOT = Path(__file__).resolve().parents[1]
ANNOTATION_SHA = "e8c7f7908f1d7278341fae127d0da654f102f11bd7b21d8aeefa635b8c810b6f"


def validation_input(image, device):
    """Match batch=1 validation dataset: ceil-resize, rect batch shape with .5 pad, stride 32."""
    h, w = image.shape[:2]
    ratio = 640 / max(h, w)
    h1, w1 = min(math.ceil(h * ratio), 640), min(math.ceil(w * ratio), 640)
    scaled = cv2.resize(image, (w1, h1), interpolation=cv2.INTER_LINEAR) if ratio != 1 else image
    r = h / w
    final_shape = tuple(32 * math.ceil(x * 640 / 32 + 0.5) for x in (min(1.0, r), min(1.0, 1 / r)))
    padded = LetterBox(new_shape=final_shape, scaleup=False)(image=scaled)
    pad = (round((final_shape[1] - w1) / 2 - 0.1), round((final_shape[0] - h1) / 2 - 0.1))
    tensor = torch.from_numpy(np.ascontiguousarray(padded[:, :, ::-1].transpose(2, 0, 1)))
    return tensor.unsqueeze(0).to(device).float().div_(255), ((h1 / h, w1 / w), pad)


def masks_to_rle(proto, predictions, padded_shape, image_shape, ratio_pad):
    # Limit peak memory on the laptop. Each original-size binary mask gets its own lossless COCO RLE.
    result = []
    for part in predictions.split(16):
        masks = ops.process_mask_native(proto, part[:, 6:], part[:, :4], padded_shape).to(torch.uint8)
        planes = masks.cpu().numpy()
        for plane in planes:
            mask = ops.scale_image(plane[:, :, None], image_shape, ratio_pad=ratio_pad)
            rle = mask_api.encode(np.asfortranarray(mask[:, :, 0]))
            result.append({"size": rle["size"], "counts": rle["counts"].decode("ascii")})
    return result


def predict_image(model, image, device, category_ids):
    inp, ratio_pad = validation_input(image, device)
    pred, auxiliary = model(inp)
    detections = ops.non_max_suppression(
        pred, 0.001, 0.7, multi_label=True, max_det=300, nc=len(category_ids)
    )[0]
    shape = inp.shape[2:]
    if len(detections) == 0:
        return [], list(shape)
    encoded = masks_to_rle(auxiliary[-1][0], detections, shape, image.shape[:2], ratio_pad)
    coordinates = ops.scale_boxes(shape, detections[:, :4].clone(), image.shape[:2], ratio_pad)
    boxes = ops.xyxy2xywh(coordinates)
    boxes[:, :2] -= boxes[:, 2:] / 2
    records = []
    for box, (score, cls), mask in zip(boxes.tolist(), detections[:, 4:6].tolist(), encoded):
        records.append(
            {
                "category_id": category_ids[int(cls)],
                "bbox": [round(x, 3) for x in box],
                "score": round(score, 5),
                "segmentation": mask,
            }
        )
    return records, list(shape)


@torch.inference_mode()
def run(args):
    upstream = ROOT / "third_party/yoloe"
    if not Path(ultralytics.__file__).resolve().is_relative_to(upstream):
        raise RuntimeError("Install the project environment with the pinned THU-MIG/yoloe submodule.")
    ann_sha = sha256(args.annotations)
    if ann_sha != ANNOTATION_SHA:
        raise ValueError("Expected the official, unmodified COCO instances_val2017.json")
    coco = json.loads(args.annotations.read_text())
    images = select_images(coco["images"], args.count)
    categories = sorted(coco["categories"], key=lambda item: item["id"])
    names = [c["name"] for c in categories]
    category_ids = [c["id"] for c in categories]
    if args.output.exists():
        raise FileExistsError(f"Choose a new output directory: {args.output}")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device)
    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    weights = args.weights.resolve()
    start = datetime.now(UTC).isoformat()
    detector = YOLOE(str(weights)).to(device)
    model = detector.model.eval()
    with TemporaryDirectory(prefix=".coco-", dir=args.output.parent) as temp:
        staging = Path(temp) / "result"
        staging.mkdir()
        meta = {}
        if args.mode == "text":
            encoder = args.mobileclip.resolve()
            if encoder.name != "mobileclip_blt.pt" or not encoder.is_file():
                raise ValueError("Expected mobileclip_blt.pt")
            with chdir(encoder.parent):
                embeddings = detector.get_text_pe(names)
            detector.set_classes(names, embeddings)
            np.save(staging / "text-pe.npy", embeddings.cpu().numpy(), allow_pickle=False)
            meta = {
                "encoder_sha256": sha256(encoder),
                "projected_embeddings_sha256": sha256(staging / "text-pe.npy"),
            }
        else:
            if not model.model[-1].is_fused or [model.names[i] for i in range(len(names))] != names:
                raise ValueError("Expected a transferred/fused COCO-80 checkpoint in the official name order")
        model.fuse(verbose=False)
        pred_file = staging / "predictions.jsonl.gz"
        image_hashes = {}
        histogram = Counter()
        n_predictions = 0
        with (
            pred_file.open("wb") as raw,
            gzip.GzipFile(fileobj=raw, filename="", mode="wb", mtime=0, compresslevel=3) as gz,
        ):
            for index, im in enumerate(images, start=1):
                path = args.images / im["file_name"]
                content = path.read_bytes()
                image_hashes[im["id"]] = hashlib.sha256(content).hexdigest()
                image = cv2.imdecode(np.frombuffer(content, np.uint8), cv2.IMREAD_COLOR)
                if image is None or list(image.shape[:2]) != [im["height"], im["width"]]:
                    raise ValueError(f"Missing or unexpected image size for {im['file_name']}")
                records, shape = predict_image(model, image, device, category_ids)
                histogram["x".join(map(str, shape))] += 1
                n_predictions += len(records)
                record = {"image_id": im["id"], "detections": records}
                gz.write((json.dumps(record, separators=(",", ":"), allow_nan=False) + "\n").encode())
                if index % 50 == 0 or index == len(images):
                    print(f"{index}/{len(images)} images, {n_predictions} detections", flush=True)
        manifest = {
            "mode": args.mode,
            "checkpoint": weights.name,
            "checkpoint_sha256": sha256(weights),
            **meta,
            "annotation_sha256": ann_sha,
            "predictions_sha256": sha256(pred_file),
            "image_ids": [im["id"] for im in images],
            "image_sha256": image_hashes,
            "selection": "all sorted COCO val2017 IDs"
            if not args.count
            else f"seed 42 sample of {args.count} from sorted IDs",
            "categories": {item["id"]: item["name"] for item in categories},
            "detections": n_predictions,
            "protocol": {
                "imgsz": 640,
                "rect": True,
                "batch": 1,
                "stride": 32,
                "val_pad": 0.5,
                "input_shape_counts": histogram,
                "half": False,
                "multi_label": True,
                "conf": 0.001,
                "iou": 0.7,
                "max_det": 300,
                "TTA": False,
                "mask": "upstream process_mask_native -> uint8 -> unpad and resize to original -> COCO RLE",
            },
            "environment": {
                "torch": str(torch.__version__),
                "opencv": cv2.__version__,
                "device": str(device),
                "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
                "upstream": subprocess.check_output(
                    ["git", "-C", str(upstream), "rev-parse", "HEAD"], text=True
                ).strip(),
            },
            "started_utc": start,
            "finished_utc": datetime.now(UTC).isoformat(),
        }
        (staging / "manifest.json").write_text(json.dumps(manifest, indent=2, allow_nan=False) + "\n")
        staging.rename(args.output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("transferred", "text"), required=True)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--mobileclip", type=Path, default=ROOT / "weights/mobileclip_blt.pt")
    parser.add_argument("--images", type=Path, required=True)
    parser.add_argument("--annotations", type=Path, required=True)
    parser.add_argument("--count", type=int, default=128, help="fixed seed-42 subset, or 0 for all 5000")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    run(parser.parse_args())
