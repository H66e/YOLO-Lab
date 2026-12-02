"""Train only the three folded classification convolutions on a registered COCO128-seg split."""
import argparse
from copy import copy, deepcopy
from datetime import datetime, timezone
import gzip
import hashlib
import json
from pathlib import Path
import random
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from zipfile import ZipFile

import cv2
import numpy as np
from pycocotools import mask as mask_api
import torch
from ultralytics import YOLOE
from ultralytics.data.augment import LetterBox
from ultralytics.data.utils import polygons2masks
from ultralytics.utils import DEFAULT_CFG, ops
from ultralytics.utils.loss import v8SegmentationLoss

from evaluate_coco import score, sha256

ROOT = Path(__file__).resolve().parents[1]
ARCHIVE_SHA = "8219f78b7d5ec2a164b2f8bca873918c34d275bc94e3bd87cf01b15d97fe1cad"
SIZE = 320
SEEDS = (42, 43, 44)


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n")


def read_archive(path, category_ids, names, *, all_annotations=False):
    if sha256(path) != ARCHIVE_SHA:
        raise ValueError("Expected the registered COCO128-seg.zip archive.")
    samples = {}
    records = []
    images = []
    letterbox = LetterBox(new_shape=(SIZE, SIZE), auto=False)
    with ZipFile(path) as archive:
        files = sorted(name for name in archive.namelist() if name.endswith(".jpg"))
        for filename in files:
            image_id = int(Path(filename).stem)
            original = cv2.imdecode(np.frombuffer(archive.read(filename), np.uint8), cv2.IMREAD_COLOR)
            h, w = original.shape[:2]
            images.append({"id": image_id, "height": h, "width": w, "file_name": Path(filename).name})
            canvas = letterbox(image=original)
            gain = SIZE / max(w, h)
            padx = round((SIZE - round(w * gain)) / 2 - 0.1)
            pady = round((SIZE - round(h * gain)) / 2 - 0.1)
            labels = filename.replace("/images/", "/labels/").replace(".jpg", ".txt")
            polygons, boxes, classes = [], [], []
            # These two images have no label file in the pinned release and are background samples.
            label_text = "" if image_id in {250, 508} else archive.read(labels).decode()
            for line in label_text.splitlines():
                if not line.strip():
                    continue
                parts = np.array(line.split(), dtype=np.float32)
                class_id = int(parts[0])
                polygon = parts[1:].reshape(-1, 2) * np.array([w, h], np.float32)
                xy = polygon.min(axis=0)
                wh = polygon.max(axis=0) - xy
                segment = polygon.flatten().tolist()
                rle = mask_api.frPyObjects([segment], h, w)[0]
                records.append({
                    "image_id": image_id, "category_id": category_ids[class_id], "id": len(records) + 1,
                    "bbox": [*xy.tolist(), *wh.tolist()], "area": float(mask_api.area(rle)),
                    "segmentation": [segment], "iscrowd": 0,
                })
                polygons.append(polygon * gain + np.array([padx, pady], np.float32))
                center = (xy + wh / 2) * gain + [padx, pady]
                boxes.append(np.concatenate((center, wh * gain)) / SIZE)
                classes.append(class_id)
            masks = (polygons2masks((SIZE, SIZE), polygons, color=1, downsample_ratio=4)
                     if polygons else np.zeros((0, SIZE // 4, SIZE // 4), dtype=np.uint8))
            samples[image_id] = {
                "image": torch.from_numpy(np.ascontiguousarray(canvas.transpose(2, 0, 1)[::-1])),
                "boxes": torch.from_numpy(np.asarray(boxes, dtype=np.float32).reshape(-1, 4)),
                "classes": torch.tensor(classes, dtype=torch.float32), "masks": torch.from_numpy(masks),
                "shape": (h, w),
            }
    if len(samples) != 128:
        raise ValueError("Unexpected image count in COCO128-seg.")
    selected = set(random.Random(42).sample(sorted(samples), 96))
    train_ids = sorted(selected)
    heldout_ids = sorted(set(samples) - selected)
    gt = {
        "info": {"description": "COCO128-seg held-out polygons, converted from YOLO labels"},
        "images": [im for im in images if all_annotations or im["id"] not in selected],
        "annotations": [r for r in records if all_annotations or r["image_id"] not in selected],
        "categories": [{"id": i, "name": n} for i, n in zip(category_ids, names)],
    }
    return samples, train_ids, heldout_ids, gt


def make_model(weights, names, pe, device):
    model = YOLOE(str(weights)).model.eval().float().to(device)
    model.set_classes(names, pe.to(device))
    head = model.model[-1]
    if head.is_fused:
        raise ValueError("Expected the open, unfused checkpoint.")
    head.fuse(model.pe)
    model.requires_grad_(False)
    for level in head.cv3:
        level[-1] = deepcopy(level[-1]).requires_grad_(True)
    model.args = copy(DEFAULT_CFG)
    model.args.overlap_mask = False
    model.args.load_vp = False
    return model


def state_hash(model, keys):
    digest = hashlib.sha256()
    state = model.state_dict()
    for name in sorted(keys):
        arr = state[name].detach().cpu().contiguous().numpy()
        digest.update(f"{name}:{arr.dtype}:{arr.shape}".encode())
        digest.update(arr.tobytes())
    return digest.hexdigest()


def batch_samples(samples, ids, device):
    items = [samples[i] for i in ids]
    return {
        "img": torch.stack([item["image"] for item in items]).to(device).float().div_(255),
        "cls": torch.cat([item["classes"] for item in items]).to(device),
        "masks": torch.cat([item["masks"] for item in items]).to(device),
        "bboxes": torch.cat([item["boxes"] for item in items]).to(device),
        "batch_idx": torch.cat([torch.full((len(item["boxes"]),), i) for i, item in enumerate(items)]).to(device),
    }


def train(model, samples, ids, seed, device):
    rng = random.Random(seed)
    optimizer = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad), lr=0.001, weight_decay=0.025)
    criterion = v8SegmentationLoss(model)
    # The loss needs raw feature maps. Only the head's control flag changes; every BN stays in eval mode.
    model.eval()
    model.model[-1].training = True
    history = []
    for epoch in range(1, 9):
        order = ids.copy()
        rng.shuffle(order)
        components = []
        for start in range(0, len(order), 8):
            batch = batch_samples(samples, order[start:start + 8], device)
            optimizer.zero_grad(set_to_none=True)
            prediction = model(batch["img"])
            loss, parts = criterion(prediction, batch)
            if not torch.isfinite(loss):
                raise ValueError(f"Nonfinite training loss in seed {seed}, epoch {epoch}")
            loss.backward()
            optimizer.step()
            components.append(parts.cpu().tolist())
        history.append({"epoch": epoch, "image_order": order, "batch_losses_box_seg_cls_dfl": components})
    model.eval()
    return history


@torch.inference_mode()
def save_predictions(model, samples, ids, categories, gt_path, folder, device, dataset="COCO128-seg held-out 32"):
    folder.mkdir()
    pred_path = folder / "predictions.jsonl.gz"
    with pred_path.open("wb") as raw, gzip.GzipFile(filename="", fileobj=raw, mode="wb", mtime=0) as stream:
        for image_id in ids:
            item = samples[image_id]
            inp = item["image"][None].to(device).float().div_(255)
            decoded, (_, _, proto) = model(inp)
            det = ops.non_max_suppression(decoded, 0.001, 0.7, max_det=300, multi_label=True, nc=len(categories))[0]
            records = []
            if len(det):
                det[:, :4] = ops.scale_boxes((SIZE, SIZE), det[:, :4], item["shape"])
                for part in det.split(16):
                    masks = ops.process_mask_native(proto[0], part[:, 6:], part[:, :4], item["shape"]).byte().cpu().numpy()
                    for box, mask in zip(part[:, :6].tolist(), masks):
                        x1, y1, x2, y2, conf, cls = box
                        rle = mask_api.encode(np.asfortranarray(mask))
                        records.append({"category_id": categories[int(cls)], "bbox": [x1, y1, x2 - x1, y2 - y1],
                                        "score": conf, "segmentation": {"size": rle["size"], "counts": rle["counts"].decode()}})
            stream.write(json.dumps({"image_id": image_id, "detections": records}, separators=(",", ":")).encode() + b"\n")
    write_json(folder / "manifest.json", {"dataset": dataset, "image_ids": ids, "annotation_sha256": sha256(gt_path),
                                         "predictions_sha256": sha256(pred_path)})
    result = folder / "metrics.json"
    score(SimpleNamespace(run=folder, annotations=gt_path, count=None, verify=None, output=result))
    metrics = json.loads(result.read_text())
    return {name: metrics[name]["metrics"]["AP"] * 100 for name in ("bbox", "segm")}


def run(args, output):
    started = datetime.now(timezone.utc).isoformat()
    import ultralytics
    if not Path(ultralytics.__file__).resolve().is_relative_to(ROOT / "third_party/yoloe"):
        raise RuntimeError("Expected the pinned YOLOE code.")
    meta = json.loads(args.embeddings.with_name("manifest.json").read_text())
    if (meta["checkpoint_sha256"] != sha256(args.weights)
            or meta["projected_embeddings_sha256"] != sha256(args.embeddings)):
        raise ValueError("Checkpoint or text embeddings differ from the text-prompt run.")
    categories = sorted(map(int, meta["categories"]))
    names = [meta["categories"][str(i)] for i in categories]
    samples, train_ids, heldout_ids, gt = read_archive(args.archive, categories, names)
    gt_path = output / "heldout-annotations.json"
    write_json(gt_path, gt)
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.manual_seed(42)
    device = torch.device(args.device)
    pe = torch.from_numpy(np.load(args.embeddings, allow_pickle=False))
    base = make_model(args.weights, names, pe, device)
    trainable = {name for name, p in base.named_parameters() if p.requires_grad}
    if len(trainable) != 6:
        raise RuntimeError(f"Expected weight and bias for each of 3 scales, got {trainable}")
    fixed = set(base.state_dict()) - trainable
    initial_fixed = state_hash(base, fixed)
    initial_trainable = state_hash(base, trainable)
    zero = save_predictions(base, samples, heldout_ids, categories, gt_path, output / "zero", device)
    results = {}
    for seed in SEEDS:
        model = deepcopy(base)
        history = train(model, samples, train_ids, seed, device)
        if state_hash(model, fixed) != initial_fixed or state_hash(model, trainable) == initial_trainable:
            raise RuntimeError("Freeze or update invariant failed.")
        folder = output / f"seed{seed}"
        results[seed] = save_predictions(model, samples, heldout_ids, categories, gt_path, folder, device)
        write_json(folder / "training.json", {"seed": seed, "epochs": history, "fixed_state_sha256": initial_fixed,
                   "final_trainable_sha256": state_hash(model, trainable)})
        state = model.state_dict()
        np.savez_compressed(folder / "classification-head.npz", **{k: state[k].cpu().numpy() for k in sorted(trainable)})
        del model
    aggregate = {
        kind: {"mean": float(np.mean([result[kind] for result in results.values()])),
               "sample_std": float(np.std([result[kind] for result in results.values()], ddof=1))}
        for kind in zero
    }
    write_json(output / "summary.json", {
        "dataset": "COCO128-seg 96/32 fixed split", "image_size": SIZE, "batch": 8, "epochs": 8,
        "optimizer": "AdamW", "lr": 0.001, "weight_decay": 0.025, "betas": [0.9, 0.999],
        "weight_decay_applied_to": "weights and biases of all three fitted convolutions",
        "augment": False, "amp": False, "ema": False, "loss_gains_box_seg_cls_dfl": [7.5, 7.5, 0.5, 1.5],
        "train_ids": train_ids, "heldout_ids": heldout_ids, "training_instances": sum(len(samples[i]["boxes"]) for i in train_ids),
        "heldout_instances": len(gt["annotations"]), "heldout_categories": len({row["category_id"] for row in gt["annotations"]}),
        "trainable_tensors": sorted(trainable), "trainable_parameters": sum(p.numel() for p in base.parameters() if p.requires_grad),
        "fixed_state_sha256": initial_fixed, "initial_trainable_sha256": initial_trainable,
        "zero_step_ap_pct": zero, "final_ap_pct": results, "final_three_seed_ap_pct": aggregate,
        "archive_sha256": sha256(args.archive), "weight_sha256": sha256(args.weights),
        "embedding_sha256": sha256(args.embeddings), "script_sha256": sha256(Path(__file__)),
        "upstream": meta["environment"]["upstream"], "torch": str(torch.__version__), "cuda": torch.version.cuda,
        "device": torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu",
        "started_utc": started, "finished_utc": datetime.now(timezone.utc).isoformat(),
    })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=Path, default=ROOT / "weights/yoloe-v8s-seg.pt")
    parser.add_argument("--embeddings", type=Path, default=ROOT / "artifacts/coco-text128/text-pe.npy")
    parser.add_argument("--archive", type=Path, default=ROOT / "data/coco128-seg.zip")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--out", type=Path, required=True, help="New output directory")
    args = parser.parse_args()
    if args.out.exists():
        raise FileExistsError(f"Choose a new output directory: {args.out}")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=args.out.parent, prefix=".probe-") as temp:
        staging = Path(temp) / "result"
        staging.mkdir()
        run(args, staging)
        staging.rename(args.out)


if __name__ == "__main__":
    main()
