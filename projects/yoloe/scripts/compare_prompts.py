"""Compare text, cross-image visual and full-vocabulary prompt-free YOLOE detections."""
import argparse
from collections import Counter, defaultdict
from contextlib import chdir
from datetime import datetime, timezone
import gzip
import hashlib
import json
from pathlib import Path
import subprocess
import tempfile

import numpy as np
from PIL import Image
from pycocotools.coco import COCO

from evaluate_coco import evaluate, select_images, sha256
from fetch_assets import ANN_SHA, ASSETS

ROOT = Path(__file__).resolve().parents[1]
UPSTREAM = ROOT / "third_party/yoloe"
CATEGORIES = {"person": 1, "car": 3, "bus": 6, "dog": 18, "bottle": 44, "chair": 62}
TAG_FILE = UPSTREAM / "tools/ram_tag_list.txt"
CONDITIONS = ("text", "visual-1", "visual-3", "prompt-free")


def dump(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n")


def shared_lookup(names):
    if any(names.count(name) != 1 for name in CATEGORIES):
        raise ValueError("Each selected COCO name must appear exactly once in the model vocabulary")
    return {names.index(name): cat_id for name, cat_id in CATEGORIES.items()}


def make_manifest(args):
    annotation_digest = sha256(args.annotations)
    if annotation_digest != ANN_SHA:
        raise ValueError("Expected the original COCO instances_val2017.json")
    annotations = json.loads(args.annotations.read_text())
    cats = sorted(annotations["categories"], key=lambda cat: cat["id"])
    if {cat["name"]: cat["id"] for cat in cats if cat["name"] in CATEGORIES} != CATEGORIES:
        raise ValueError("COCO category mapping differs from protocol")
    if len(annotations["images"]) != 5000 or len(cats) != 80:
        raise ValueError("Supply the original 5000-image, 80-category instances_val2017.json")
    images = [{"id": image["id"], "file_name": image["file_name"], "size_wh": [image["width"], image["height"]],
               "sha256": sha256(args.images / image["file_name"])}
              for image in select_images(annotations["images"], 128)]
    query_ids = {im["id"] for im in images}
    query_hashes = {im["sha256"] for im in images}
    counts = Counter(a["category_id"] for a in annotations["annotations"]
                     if not a["iscrowd"] and a["image_id"] in query_ids)
    if any(counts[i] < 5 for i in CATEGORIES.values()):
        raise ValueError("Fewer than five non-crowd query instances for a selected class")

    support = {name: [] for name in CATEGORIES}
    for label in sorted((args.support / "labels/train2017").glob("*.txt")):
        biggest = {}
        for line in label.read_text().splitlines():
            class_index, *coords = line.split()
            name = cats[int(class_index)]["name"]
            if name not in support or len(support[name]) == 3:
                continue
            box = list(map(float, coords))
            if len(box) != 4 or min(box[2:]) <= 0:
                raise ValueError(f"Invalid YOLO box in {label}")
            if name not in biggest or box[2] * box[3] > biggest[name][2] * biggest[name][3]:
                biggest[name] = box
        if biggest:
            filename = label.with_suffix(".jpg").name
            jpeg = args.support / "images/train2017" / filename
            with Image.open(jpeg) as im:
                size = im.size
            digest = sha256(jpeg)
            if int(label.stem) in query_ids or digest in query_hashes:
                raise ValueError(f"Support image overlaps query set: {jpeg.name}")
            for name, box in biggest.items():
                support[name].append({"image_id": int(label.stem), "file_name": filename, "size_wh": size,
                                      "box_xywh_normalized": box, "sha256": digest, "label_sha256": sha256(label)})
    if any(len(refs) != 3 for refs in support.values()):
        raise ValueError("Each class requires three distinct support images")
    return {"annotations_sha256": annotation_digest, "queries": images,
            "non_crowd_counts": {name: counts[i] for name, i in CATEGORIES.items()}, "support": support}


def image_tensor(bgr, device):
    import torch
    rgb_chw = np.ascontiguousarray(bgr[:, :, ::-1].transpose(2, 0, 1))
    return torch.from_numpy(rgb_chw).to(device).float().div_(255)[None]


def encode_reference_box(model, transform, path, ref, letterbox, device):
    import cv2

    bgr = cv2.imread(str(path))
    if bgr is None or tuple(ref["size_wh"]) != bgr.shape[1::-1]:
        raise ValueError(f"Unexpected support image geometry: {path}")
    x, y, w, h = ref["box_xywh_normalized"]
    coords = np.array([[x - w / 2, y - h / 2, x + w / 2, y + h / 2]], dtype=np.float32)
    coords *= np.array([*ref["size_wh"], *ref["size_wh"]], dtype=np.float32)
    label = transform.process_box_label(bgr, coords, np.array([0]), letterbox)
    mask = label["visuals"].unsqueeze(0).to(device)
    if not mask.any():
        raise ValueError(f"Prompt vanished on the SAVPE grid: {path.name}")
    vector = model.get_visual_pe(image_tensor(label["img"], device), mask)
    return vector, coords


def visual_prototypes(model, manifest, support_root, letterbox, device):
    import torch
    from ultralytics.models.yolo.yoloe.predict_vp import YOLOEVPSegPredictor

    transform = YOLOEVPSegPredictor(overrides={"verbose": False, "save": False})
    one, three = [], []
    reference_check = {}
    for name in CATEGORIES:
        vectors = []
        for ref in manifest["support"][name]:
            path = support_root / "images/train2017" / ref["file_name"]
            vector, coords = encode_reference_box(model, transform, path, ref, letterbox, device)
            if not reference_check:
                model.predict(str(path), device=device, imgsz=640, verbose=False, save=False,
                              project=str(ROOT / "runs"), name="visual-api-check",
                              prompts={"bboxes": coords, "cls": np.array([0])},
                              predictor=YOLOEVPSegPredictor, return_vpe=True)
                delta = (vector - model.predictor.vpe).abs().max().item()
                model.predictor = None
                if delta > 1e-5:
                    raise ValueError(f"Visual embedding differs from public VP predictor: {delta}")
                reference_check = {"name": name, "image_id": ref["image_id"], "max_abs_vector_error": delta}
            vectors.append(vector)
        one.append(vectors[0])
        three.append(torch.nn.functional.normalize(torch.stack(vectors).mean(0), dim=-1))
    return torch.cat(one, dim=1), torch.cat(three, dim=1), reference_check


def encode_names(model, names, device):
    """Bound text encoder memory while using the author's tokenization, normalization and RepRTA."""
    import torch
    from ultralytics.nn.text_model import build_text_model

    encoder = build_text_model(model.model.args["text_model"], device=device)
    features = []
    for start in range(0, len(names), 32):
        tokens = encoder.tokenize(names[start:start + 32])
        features.append(encoder.encode_text(tokens))
    return model.model.model[-1].get_tpe(torch.cat(features)[None])


def predict(model, names, images, image_dir, letterbox, device):
    import cv2
    from ultralytics.utils import ops

    result = []
    for im in images:
        jpeg = (image_dir / im["file_name"]).read_bytes()
        if hashlib.sha256(jpeg).hexdigest() != im["sha256"]:
            raise ValueError(f"Changed JPEG for query {im['id']}")
        source = cv2.imdecode(np.frombuffer(jpeg, dtype=np.uint8), cv2.IMREAD_COLOR)
        if source is None or tuple(im["size_wh"]) != source.shape[1::-1]:
            raise ValueError(f"Unexpected JPEG geometry for query {im['id']}")
        tensor = image_tensor(letterbox(image=source), device)
        pred = model.model(tensor)[0]
        boxes = ops.non_max_suppression(pred, conf_thres=.001, iou_thres=.7, max_det=300,
                                        multi_label=False, nc=len(names))[0]
        boxes[:, :4] = ops.scale_boxes(tensor.shape[2:], boxes[:, :4], source.shape)
        rows = []
        for x1, y1, x2, y2, score, index in boxes[:, :6].cpu().tolist():
            rows.append([int(index), score, x1, y1, x2 - x1, y2 - y1])
        result.append({"image_id": im["id"], "boxes": rows})
    return result


def archive_predictions(out, condition, records):
    path = out / (condition + ".json.gz")
    raw = json.dumps(records, separators=(",", ":"), allow_nan=False).encode()
    path.write_bytes(gzip.compress(raw, mtime=0))
    print(f"{condition}: {len(records)} queries", flush=True)
    return sha256(path)


def score(annotations, manifest, out):
    if sha256(annotations) != manifest["annotations_sha256"]:
        raise ValueError("Annotation digest differs from this run")
    ids = [im["id"] for im in manifest["queries"]]
    all_gt = json.loads(annotations.read_text())
    selected_ids = set(ids)
    selected_cats = set(CATEGORIES.values())
    gt = COCO()
    gt.dataset = {**all_gt, "categories": [c for c in all_gt["categories"] if c["id"] in selected_cats],
                  "images": [im for im in all_gt["images"] if im["id"] in selected_ids],
                  "annotations": [a for a in all_gt["annotations"]
                                  if a["image_id"] in selected_ids and a["category_id"] in selected_cats]}
    gt.createIndex()
    if sha256(TAG_FILE) != manifest["ram_tags_sha256"]:
        raise ValueError("Vocabulary differs from inference")
    result = {}
    for condition in CONDITIONS:
        names = TAG_FILE.read_text().splitlines() if condition == "prompt-free" else list(CATEGORIES)
        mapping = shared_lookup(names)
        path = out / (condition + ".json.gz")
        if sha256(path) != manifest["prediction_sha256"][condition]:
            raise ValueError(f"Prediction digest mismatch: {condition}")
        with gzip.open(path, "rt") as stream:
            records = json.load(stream)
        if [r["image_id"] for r in records] != ids:
            raise ValueError(f"Query IDs mismatch: {condition}")
        rows = defaultdict(list)
        total = 0
        for record in records:
            total += len(record["boxes"])
            for index, conf, x, y, w, h in record["boxes"]:
                if index in mapping:
                    cat = mapping[index]
                    rows[cat].append({"image_id": record["image_id"], "category_id": cat,
                                      "score": conf, "bbox": [x, y, w, h]})
        result[condition] = {"raw_detections": total, "scored_detections": sum(map(len, rows.values())),
                             **evaluate(gt, rows, ids, "bbox")}
    return result


def run(args, out):
    import cv2
    import torch
    import ultralytics
    from ultralytics import YOLOE
    from ultralytics.data.augment import LetterBox

    if not Path(ultralytics.__file__).resolve().is_relative_to(UPSTREAM):
        raise RuntimeError("Install the project environment with the pinned THU-MIG/yoloe submodule")
    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    names = list(CATEGORIES)
    tags = TAG_FILE.read_text().splitlines()
    shared_lookup(tags)
    weight_digests = {}
    for key in ("model", "prompt-free", "encoder"):
        path, _, expected = ASSETS[key]
        filename = Path(path).name
        actual = sha256(args.weights / filename)
        if actual != expected:
            raise ValueError(f"Official asset SHA-256 mismatch: {filename}")
        weight_digests[filename] = actual
    manifest = make_manifest(args)
    manifest.update({
        "started_utc": datetime.now(timezone.utc).isoformat(), "upstream": subprocess.check_output(
            ["git", "-C", str(UPSTREAM), "rev-parse", "HEAD"], text=True).strip(),
        "scripts_sha256": {p.name: sha256(p) for p in (Path(__file__), Path(__file__).with_name("evaluate_coco.py"))},
        "torch": str(torch.__version__), "device": torch.cuda.get_device_name(args.device)
        if args.device.startswith("cuda") else args.device, "ram_tags_sha256": sha256(TAG_FILE),
        "ram_tags_count": len(tags), "shared_names": CATEGORIES, "pf_output_index_to_coco_id": shared_lookup(tags),
        "protocol": {"imgsz": [640, 640], "rect": False, "batch": 1, "precision": "fp32",
                     "confidence": .001, "iou_nms": .7, "nms_multi_label": False, "max_det": 300,
                     "pf_lrpc_confidence": .001, "pf_head_max_det_setting": 1000,
                     "reference_shots": [1, 3], "pf_text_batch_size": 32,
                     "geometry": "upstream LetterBox(auto=False), then RGB CHW / 255"},
        "prediction_format": "per image: boxes [model_class_index, score, x, y, w, h] in original pixels",
        "prediction_sha256": {}, "weight_sha256": weight_digests,
    })
    letterbox = LetterBox((640, 640), auto=False, stride=32)
    with torch.inference_mode(), chdir(args.weights):
        base = YOLOE("yoloe-v8s-seg.pt").to(args.device).eval()
        one, three, check = visual_prototypes(base, manifest, args.support, letterbox, args.device)
        manifest["public_api_visual_check"] = check
        text = base.get_text_pe(names)
        for condition, embeddings in zip(CONDITIONS[:3], (text, one, three)):
            base.set_classes(names, embeddings)
            records = predict(base, names, manifest["queries"], args.images, letterbox, args.device)
            manifest["prediction_sha256"][condition] = archive_predictions(out, condition, records)

        # get_vocab() in upstream encodes every tag at once. Do the identical operations in text batches.
        vocab_pe = encode_names(base, tags, args.device)
        base.set_classes(tags, vocab_pe)
        base.model.fuse(verbose=False)
        vocab = torch.nn.ModuleList(head[-1] for head in base.model.model[-1].cv3)
        pf = YOLOE("yoloe-v8s-seg-pf.pt").to(args.device).eval()
        pf.set_vocab(vocab, names=tags)
        head = pf.model.model[-1]
        head.is_fused, head.conf, head.max_det = True, .001, 1000
        records = predict(pf, tags, manifest["queries"], args.images, letterbox, args.device)
        manifest["prediction_sha256"]["prompt-free"] = archive_predictions(out, "prompt-free", records)
    manifest["finished_utc"] = datetime.now(timezone.utc).isoformat()
    dump(out / "manifest.json", manifest)
    dump(out / "metrics.json", score(args.annotations, manifest, out))


def plot_class_ap(metrics, destination):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    labels = ("Text", "Visual (1)", "Visual (3)", "Prompt-free")
    colors = ("#1d4e89", "#be5639", "#11745d", "#7652a2")
    markers = ("o", "^", "s", "D")
    fig, ax = plt.subplots(figsize=(8.8, 4.5), layout="constrained")
    x = np.arange(len(CATEGORIES))
    for offset, (mode, label, color, marker) in enumerate(zip(CONDITIONS, labels, colors, markers)):
        values = [100 * metrics[mode]["per_class_AP"][str(cat)] for cat in CATEGORIES.values()]
        ax.scatter(x + (offset - 1.5) * 0.12, values, color=color, marker=marker, label=label, s=50, zorder=3)
    ax.set_xticks(x, CATEGORIES.keys())
    ax.set_xlim(-.55, len(x) - .45)
    ax.set_ylim(0, 100)
    ax.set_ylabel("COCO bbox AP (0–100)")
    ax.set_title("Prompt comparison on the same 128 query images")
    ax.grid(axis="y", color="#dedede")
    ax.legend(loc="upper center", bbox_to_anchor=(.5, -.08), ncol=4, frameon=False)
    destination.parent.mkdir(exist_ok=True, parents=True)
    fig.savefig(destination, dpi=160)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--annotations", type=Path, required=True, help="Original instances_val2017.json")
    parser.add_argument("--out", type=Path, required=True, help="New run directory or archived run for replay")
    parser.add_argument("--images", type=Path, help="Directory containing val2017 JPEGs")
    parser.add_argument("--support", type=Path, help="Extracted COCO128 directory")
    parser.add_argument("--weights", type=Path, default=ROOT / "weights")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--replay", action="store_true", help="Check all archived bbox and per-class metrics on CPU")
    parser.add_argument("--figure", type=Path, help="With --replay, plot the verified per-class AP")
    args = parser.parse_args()
    args.annotations, args.out = args.annotations.resolve(), args.out.resolve()
    if args.replay:
        manifest = json.loads((args.out / "manifest.json").read_text())
        actual = score(args.annotations, manifest, args.out)
        if actual != json.loads((args.out / "metrics.json").read_text()):
            raise ValueError("CPU replay differs from recorded metrics")
        if args.figure:
            plot_class_ap(actual, args.figure)
        print("Four conditions: archived counts, 12 COCO metrics and all six class AP values match.")
        return
    if args.figure:
        parser.error("--figure requires --replay")
    if not args.images or not args.support:
        parser.error("inference requires --images and --support")
    args.images, args.support, args.weights = args.images.resolve(), args.support.resolve(), args.weights.resolve()
    if args.out.exists():
        parser.error("choose a new output directory for inference")
    args.out.parent.mkdir(exist_ok=True, parents=True)
    with tempfile.TemporaryDirectory(dir=args.out.parent) as tmp:
        out = Path(tmp) / "run"
        out.mkdir()
        run(args, out)
        out.rename(args.out)


if __name__ == "__main__":
    main()
