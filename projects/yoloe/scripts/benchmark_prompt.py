"""Compare a cached class projection with the same projection folded into a YOLOE head."""
import argparse
import copy
import hashlib
import json
import platform
import random
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import numpy as np
import torch
from scipy.optimize import linear_sum_assignment
from torchvision.ops import box_iou
from ultralytics import YOLOE
from ultralytics.data.augment import LetterBox
from ultralytics.utils import ops

ROOT = Path(__file__).resolve().parents[1]
UPSTREAM = ROOT / "third_party/yoloe"
BACKENDS = ("cached", "folded")
LETTERBOX = LetterBox(new_shape=(640, 640), auto=False)
CLASSES = 80


def file_sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n")


def build_models(weights, names, embeddings, device):
    base = YOLOE(str(weights)).model.eval().float().to(device)
    if base.model[-1].is_fused:
        raise ValueError("This comparison requires the unfused promptable checkpoint.")
    # Upstream automatically folds the prompt during global fusion if 'pe' exists.
    # First fuse the shared convolution/BN layers identically in both branches.
    if hasattr(base, "pe"):
        del base.pe
    base.fuse(verbose=False)
    if base.model[-1].is_fused:
        raise RuntimeError("Unexpected prompt fusion while preparing the shared backbone.")
    base.set_classes(names, embeddings.to(device))
    folded = copy.deepcopy(base)
    folded.model[-1].fuse(folded.pe)
    if not folded.model[-1].is_fused:
        raise RuntimeError("The prompt head did not fuse.")
    return {"cached": base, "folded": folded}


def read_tensor(path, device):
    image = cv2.imread(str(path))
    if image is None:
        raise ValueError(f"Could not decode {path}")
    canvas = LETTERBOX(image=image)
    rgb = np.ascontiguousarray(canvas[:, :, ::-1].transpose(2, 0, 1))
    tensor = torch.from_numpy(rgb)[None].to(device).float().div_(255)
    return tensor, image.shape[:2]


def extract_instances(output, original_shape):
    decoded, (_, _, proto) = output
    pred = ops.non_max_suppression(decoded, conf_thres=0.25, iou_thres=0.7, nc=CLASSES, max_det=300)[0]
    if len(pred):
        pred[:, :4] = ops.scale_boxes((640, 640), pred[:, :4], original_shape)
        masks = ops.process_mask_native(proto[0], pred[:, 6:], pred[:, :4], original_shape).bool()
    else:
        masks = torch.empty((0, *original_shape), dtype=torch.bool, device=pred.device)
    return pred[:, :6].contiguous().cpu(), masks.cpu()


def end_to_end(model, path, device):
    tensor, original_shape = read_tensor(path, device)
    return extract_instances(model(tensor), original_shape)


def compare_instances(original, folded):
    boxes_a, masks_a = original
    boxes_b, masks_b = folded
    class_counts_match = True
    matched = 0
    min_box_iou = min_mask_iou = 1.0
    max_score_error = 0.0
    classes = torch.cat((boxes_a[:, 5], boxes_b[:, 5])).unique()
    for class_id in classes:
        ia = torch.where(boxes_a[:, 5] == class_id)[0]
        ib = torch.where(boxes_b[:, 5] == class_id)[0]
        class_counts_match &= len(ia) == len(ib)
        if not len(ia) or not len(ib):
            continue
        aa, bb = boxes_a[ia, :4], boxes_b[ib, :4]
        overlap = box_iou(aa, bb).numpy()
        # Clipping to the original image can collapse a box entirely into the padding.
        # For zero-union pairs, equality requires identical clipped coordinates.
        identical = (aa[:, None] == bb[None]).all(dim=2).numpy()
        overlap = np.where(np.isfinite(overlap), overlap, identical.astype(np.float32))
        rows, cols = linear_sum_assignment(overlap, maximize=True)
        min_box_iou = min(min_box_iou, float(overlap[rows, cols].min()))
        for row, col in zip(rows, cols):
            a, b = ia[row], ib[col]
            max_score_error = max(max_score_error, abs(float(boxes_a[a, 4] - boxes_b[b, 4])))
            ma, mb = masks_a[a], masks_b[b]
            union = int((ma | mb).count_nonzero())
            mask_iou = int((ma & mb).count_nonzero()) / union if union else 1.0
            min_mask_iou = min(min_mask_iou, mask_iou)
        matched += len(rows)
    passed = class_counts_match and min_box_iou >= 0.999 and min_mask_iou >= 0.995 and max_score_error <= 1e-4
    return {
        "cached_count": len(boxes_a), "folded_count": len(boxes_b), "matched": matched,
        "class_counts_match": class_counts_match, "min_box_iou": min_box_iou,
        "min_mask_iou": min_mask_iou, "max_score_error": max_score_error, "passed": passed,
    }


def compare_raw(out_a, out_b):
    a, (levels_a, _, proto_a) = out_a
    b, (levels_b, _, proto_b) = out_b
    return {
        "level_logits": max(float((la - lb).abs().max()) for la, lb in zip(levels_a, levels_b)),
        "boxes": float((a[:, :4] - b[:, :4]).abs().max()),
        "scores": float((a[:, 4:4 + CLASSES] - b[:, 4:4 + CLASSES]).abs().max()),
        "mask_coefficients": float((a[:, 4 + CLASSES:] - b[:, 4 + CLASSES:]).abs().max()),
        "prototypes": float((proto_a - proto_b).abs().max()),
    }


def measure(models, samples, tensors, device):
    rng = random.Random(20261202)
    timings = []
    for boundary in ("network", "end_to_end"):
        firsts = list(BACKENDS) * 3
        rng.shuffle(firsts)
        for round_id, first in enumerate(firsts, start=1):
            order = list(range(len(samples)))
            rng.shuffle(order)
            second = next(backend for backend in BACKENDS if backend != first)
            for position, backend in enumerate((first, second)):
                model = models[backend]
                for index in order[:12]:
                    if boundary == "network":
                        model(tensors[index])
                    else:
                        end_to_end(model, samples[index][1], device)
                for index in order:
                    image_id, path = samples[index]
                    torch.cuda.synchronize(device)
                    start = time.perf_counter_ns()
                    if boundary == "network":
                        result = model(tensors[index])
                    else:
                        result = end_to_end(model, path, device)
                    torch.cuda.synchronize(device)
                    elapsed = time.perf_counter_ns() - start
                    del result
                    timings.append({
                        "boundary": boundary, "round": round_id, "position": position,
                        "backend": backend, "image_id": image_id, "elapsed_ns": elapsed,
                    })
    return timings


def gpu_status():
    return subprocess.check_output(
        ["nvidia-smi", "--query-gpu=name,driver_version,temperature.gpu,power.draw,clocks.sm,memory.used",
         "--format=csv"], text=True,
    ).strip()


@torch.inference_mode()
def run(args, output):
    annotation = json.loads(args.annotations.read_text())
    ordered = sorted(annotation["images"], key=lambda im: im["id"])
    if len(ordered) != 5000:
        raise ValueError("Expected the complete COCO val2017 annotation index.")
    selected = sorted(random.Random(42).sample(ordered, 128), key=lambda im: im["id"])[::2]
    samples = [(im["id"], args.images / im["file_name"]) for im in selected]
    names = [c["name"] for c in sorted(annotation["categories"], key=lambda c: c["id"])]
    manifest = json.loads(args.embeddings.with_name("manifest.json").read_text())
    categories = {str(c["id"]): c["name"] for c in annotation["categories"]}
    if (manifest["mode"] != "text" or manifest["categories"] != categories
            or manifest["projected_embeddings_sha256"] != file_sha256(args.embeddings)
            or manifest["checkpoint_sha256"] != file_sha256(args.weights)
            or manifest["annotation_sha256"] != file_sha256(args.annotations)):
        raise ValueError("These inputs do not match the text-prompt evaluation manifest.")
    image_hashes = {str(i): file_sha256(path) for i, path in samples}
    if any(manifest["image_sha256"].get(i) != value for i, value in image_hashes.items()):
        raise ValueError("Some JPEGs differ from the text-prompt evaluation set.")
    embeddings = torch.from_numpy(np.load(args.embeddings, allow_pickle=False))
    if len(names) != CLASSES or embeddings.shape != (1, CLASSES, 512) or embeddings.dtype != torch.float32:
        raise ValueError(f"Expected ordered COCO80 FP32 projected embeddings, got {embeddings.shape}.")
    if not torch.cuda.is_available():
        raise RuntimeError("Registered latency measurement requires CUDA.")
    device = torch.device("cuda:0")
    cv2.setNumThreads(1)
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.manual_seed(42)
    import ultralytics
    if Path(ultralytics.__file__).resolve().parents[1] != UPSTREAM.resolve():
        raise RuntimeError("Expected the author's pinned YOLOE checkout.")
    run = {
        "started_at": datetime.now(timezone.utc).isoformat(), "gpu_before": gpu_status(),
        "upstream": subprocess.check_output(["git", "-C", str(UPSTREAM), "rev-parse", "HEAD"], text=True).strip(),
        "python": platform.python_version(), "torch": torch.__version__, "cuda": torch.version.cuda,
        "opencv": cv2.__version__, "numpy": np.__version__, "torch_threads": torch.get_num_threads(),
        "opencv_threads": cv2.getNumThreads(), "tf32": False, "cudnn_benchmark": False,
        "weights_sha256": file_sha256(args.weights), "embedding_sha256": file_sha256(args.embeddings),
        "annotations_sha256": file_sha256(args.annotations), "script_sha256": file_sha256(Path(__file__)),
        "categories_in_embedding_order": names, "images": image_hashes,
    }
    models = build_models(args.weights, names, embeddings, device)
    run["classification_channels"] = {
        name: [level[-1].out_channels for level in model.model[-1].cv3] for name, model in models.items()
    }
    tensors = []
    quality = []
    for image_id, path in samples:
        tensor, original_shape = read_tensor(path, device)
        tensors.append(tensor)
        a, b = models["cached"](tensor), models["folded"](tensor)
        raw = compare_raw(a, b)
        quality.append({
            "image_id": image_id, "raw_max_abs": raw,
            **compare_instances(extract_instances(a, original_shape), extract_instances(b, original_shape)),
        })
    write_json(output / "quality.json", quality)
    timings = measure(models, samples, tensors, device)
    write_json(output / "timings.json", timings)
    run["timings_sha256"] = file_sha256(output / "timings.json")
    run["quality_sha256"] = file_sha256(output / "quality.json")
    run["finished_at"] = datetime.now(timezone.utc).isoformat()
    run["gpu_after"] = gpu_status()
    write_json(output / "run.json", run)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=Path, default=ROOT / "weights/yoloe-v8s-seg.pt")
    parser.add_argument("--embeddings", type=Path, default=ROOT / "artifacts/coco-text128/text-pe.npy")
    parser.add_argument("--annotations", type=Path, required=True, help="COCO instances_val2017.json")
    parser.add_argument("--images", type=Path, required=True, help="Directory of the original val2017 JPEGs")
    parser.add_argument("--out", type=Path, required=True, help="New output directory")
    args = parser.parse_args()
    if args.out.exists():
        raise FileExistsError(f"Choose a new output directory: {args.out}")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".prompt-benchmark-", dir=args.out.parent) as temp:
        staging = Path(temp) / "result"
        staging.mkdir()
        run(args, staging)
        staging.rename(args.out)


if __name__ == "__main__":
    main()
