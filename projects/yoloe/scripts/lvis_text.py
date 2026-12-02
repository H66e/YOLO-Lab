"""Run the YOLOE-v8-S text checkpoint on the author's complete LVIS minival list."""

import argparse
import gzip
import hashlib
import json
import math
from contextlib import chdir
from datetime import UTC, datetime
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import numpy as np
import torch
import yaml
from evaluate_coco import sha256
from fetch_assets import ASSETS
from ultralytics import YOLOE
from ultralytics.data.augment import LetterBox
from ultralytics.nn.text_model import build_text_model
from ultralytics.utils import ops

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "third_party/yoloe"
ANN_SHA = "02301f6ccd89d1ee3d35112cb57d000c3396f34e4073066c90b2c1fbf47b55ce"
MODEL_SHA = "ac2b90ed23011495a3e86d89caeb3432a15129cac8d849ba121293c8fc1e0536"


@torch.inference_mode()
def infer(args):
    ann_path = args.annotations.resolve()
    if sha256(ann_path) != ANN_SHA or sha256(args.weights) != MODEL_SHA:
        raise ValueError(
            "Expected pinned minival annotation and open YOLOE-v8-S weights"
        )
    encoder_sha = sha256(args.encoder)
    if encoder_sha != ASSETS["encoder"][2]:
        raise ValueError("Expected the official MobileCLIP-B(LT) checksum")
    data = json.loads(ann_path.read_bytes())
    images = {im["id"]: im for im in data["images"]}
    listed = (SOURCE / "tools/lvis/minival.txt").read_text().splitlines()
    ids = [int(Path(line).stem) for line in listed]
    if len(ids) != len(set(ids)) or set(ids) != images.keys() or len(ids) != 4809:
        raise ValueError("Minival IDs differ from the pinned author's list")
    cat_ids = sorted(c["id"] for c in data["categories"])
    cfg = yaml.safe_load((SOURCE / "ultralytics/cfg/datasets/lvis.yaml").read_text())
    names = [cfg["names"][i - 1].split("/")[0] for i in cat_ids]
    if cat_ids != list(range(1, 1204)):
        raise ValueError("Unexpected LVIS class IDs")
    if args.output.exists():
        raise FileExistsError(args.output)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    start = datetime.now(UTC).isoformat()
    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    model = YOLOE(str(args.weights)).model.eval().to(args.device)
    with chdir(args.encoder.resolve().parent):
        if args.encoder.name != "mobileclip_blt.pt":
            raise ValueError("Expected the official mobileclip_blt.pt")
        text = build_text_model(model.args["text_model"], device=args.device)
        vectors = []
        for i in range(0, len(names), 32):
            part = text.encode_text(text.tokenize(names[i : i + 32]))
            vectors.append(model.model[-1].get_tpe(part.unsqueeze(0)))
    del text
    embeddings = torch.cat(vectors, dim=1)
    model.set_classes(names, embeddings)
    model.fuse(verbose=False)
    padder = LetterBox(new_shape=(640, 640), scaleup=False)
    with TemporaryDirectory(dir=args.output.parent, prefix=".lvis-") as temp:
        out = Path(temp) / "result"
        out.mkdir()
        image_digests = {}
        detections = 0
        dest = out / "predictions.jsonl.gz"
        with (
            dest.open("wb") as file,
            gzip.GzipFile(
                filename="", fileobj=file, mode="wb", compresslevel=2, mtime=0
            ) as stream,
        ):
            for index, img_id in enumerate(ids, 1):
                info = images[img_id]
                raw = (args.images / f"{img_id:012d}.jpg").read_bytes()
                image_digests[img_id] = hashlib.sha256(raw).hexdigest()
                im = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
                h, w = im.shape[:2]
                if [h, w] != [info["height"], info["width"]]:
                    raise ValueError(f"Image and annotation disagree: {img_id}")
                ratio = 640 / max(h, w)
                rh, rw = min(640, math.ceil(ratio * h)), min(640, math.ceil(ratio * w))
                scaled = (
                    cv2.resize(im, (rw, rh), interpolation=cv2.INTER_LINEAR)
                    if ratio != 1
                    else im
                )
                frame = np.ascontiguousarray(
                    padder(image=scaled)[:, :, ::-1].transpose(2, 0, 1)
                )
                tensor = (
                    torch.from_numpy(frame)
                    .to(args.device)
                    .float()
                    .unsqueeze(0)
                    .div_(255)
                )
                decoded = model(tensor)[0]
                det = ops.non_max_suppression(
                    decoded, 0.001, 0.7, multi_label=True, max_det=1000, nc=len(names)
                )[0]
                pad = (round((640 - rw) / 2 - 0.1), round((640 - rh) / 2 - 0.1))
                boxes = ops.scale_boxes(
                    (640, 640), det[:, :4], (h, w), ratio_pad=((rh / h, rw / w), pad)
                )
                xywh = ops.xyxy2xywh(boxes)
                xywh[:, :2] -= xywh[:, 2:] / 2
                rows = [
                    [cat_ids[int(c)], round(s, 5), *[round(x, 3) for x in box]]
                    for (s, c), box in zip(det[:, 4:6].tolist(), xywh.tolist())
                ]
                stream.write(
                    (
                        json.dumps(
                            [img_id, rows], separators=(",", ":"), allow_nan=False
                        )
                        + "\n"
                    ).encode()
                )
                detections += len(rows)
                if index % 250 == 0:
                    print(
                        f"LVIS {index}/{len(ids)} images, {detections} boxes",
                        flush=True,
                    )
        np.save(out / "text-pe.npy", embeddings.cpu().numpy(), allow_pickle=False)
        info = {
            "checkpoint_sha256": MODEL_SHA,
            "annotations_sha256": ANN_SHA,
            "encoder_sha256": encoder_sha,
            "class_names": names,
            "images_sha256": image_digests,
            "ordered_ids": ids,
            "detections": detections,
            "predictions_sha256": sha256(dest),
            "embeddings_sha256": sha256(out / "text-pe.npy"),
            "torch": str(torch.__version__),
            "device": args.device,
            "gpu": torch.cuda.get_device_name(args.device)
            if torch.device(args.device).type == "cuda"
            else None,
            "start_utc": start,
            "end_utc": datetime.now(UTC).isoformat(),
            "protocol": {
                "imgsz": 640,
                "shape": "square",
                "batch": 1,
                "text_batch": 32,
                "precision": "FP32",
                "conf": 0.001,
                "nms_iou": 0.7,
                "multi_label": True,
                "max_det": 1000,
                "max_det_per_category": 10000,
                "format": "one [image ID, [category ID, score, x, y, width, height][]] record per image",
            },
        }
        (out / "manifest.json").write_text(json.dumps(info, indent=2) + "\n")
        out.rename(args.output)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--images", type=Path, required=True)
    p.add_argument("--annotations", type=Path, default=ROOT / "data/lvis_minival.json")
    p.add_argument("--weights", type=Path, default=ROOT / "weights/yoloe-v8s-seg.pt")
    p.add_argument("--encoder", type=Path, default=ROOT / "weights/mobileclip_blt.pt")
    p.add_argument("--output", type=Path, default=ROOT / "artifacts/lvis-text4809")
    p.add_argument("--device", default="cuda:0")
    infer(p.parse_args())
