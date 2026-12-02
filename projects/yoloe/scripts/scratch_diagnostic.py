"""Run the registered eight-image test of the randomly initialized YOLOE-S text segmentation path."""
import argparse
from contextlib import chdir
from copy import copy
from datetime import UTC, datetime
import json
from pathlib import Path
import random
from tempfile import TemporaryDirectory

import cv2
import numpy as np
import torch
import ultralytics
from ultralytics.data.converter import coco80_to_coco91_class
from ultralytics.nn.tasks import YOLOESegModel
from ultralytics.nn.text_model import build_text_model
from ultralytics.utils import DEFAULT_CFG
from ultralytics.utils.loss import v8SegmentationLoss
import yaml

from evaluate_coco import sha256
from fetch_assets import ASSETS
from train_probe import batch_samples, read_archive, save_predictions, state_hash, write_json

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "third_party/yoloe"
YAML = SOURCE / "ultralytics/cfg/models/v8/yoloe-v8-seg.yaml"
SEEDS = (42, 43, 44)
STEPS = 200


def fixed_features(names, weights, device):
    if sha256(weights) != ASSETS["encoder"][2] or weights.name != "mobileclip_blt.pt":
        raise ValueError("Expected the pinned MobileCLIP-B(LT) checkpoint")
    with chdir(weights.parent), torch.inference_mode():
        encoder = build_text_model("mobileclip:blt", device=str(device))
        raw = encoder.encode_text(encoder.tokenize(names))[None].float()
    # Autograd saves this fixed input when differentiating RepRTA parameters.
    return raw.clone().detach()


def make_model(seed, device):
    torch.manual_seed(seed)
    cfg = yaml.safe_load(YAML.read_text())
    cfg["scale"] = "s"
    model = YOLOESegModel(cfg=cfg, verbose=False).to(device)
    model.args = copy(DEFAULT_CFG)
    model.args.overlap_mask = False
    model.args.load_vp = False
    return model


def parameter_groups(model):
    params = dict(model.named_parameters())
    groups = {key: [n for n in params if n.startswith(prefix)] for key, prefix in (
        ("first_backbone_block", "model.0."), ("reprta", "model.22.reprta."),
        ("mask_prototype", "model.22.proto."), ("savpe", "model.22.savpe."))}
    if any(not names for names in groups.values()):
        raise ValueError("The selected architecture does not have the expected modules")
    return groups


def snapshot(model, groups):
    return {group: state_hash(model, keys) for group, keys in groups.items()}


@torch.no_grad()
def evaluate_checkpoint(model, raw, names, samples, ids, cats, gt, folder, device):
    model.eval()
    model.set_classes(names, model.model[-1].get_tpe(raw))
    return save_predictions(model, samples, ids, cats, gt, folder, device, dataset="COCO128-seg same-image 8")


def train_one(seed, raw, names, samples, ids, cats, gt, folder, device):
    folder.mkdir()
    model = make_model(seed, device)
    groups = parameter_groups(model)
    initial = state_hash(model, model.state_dict())
    before = snapshot(model, groups)
    zero = evaluate_checkpoint(model, raw, names, samples, ids, cats, gt, folder / "zero", device)

    model.train()
    batch = batch_samples(samples, ids, device)
    criterion = v8SegmentationLoss(model)
    optimizer = torch.optim.AdamW(model.parameters(), lr=.001, weight_decay=.01)
    losses = []
    first_grad_norms = {}
    params = dict(model.named_parameters())
    for step in range(1, STEPS + 1):
        optimizer.zero_grad(set_to_none=True)
        prediction = model(batch["img"], tpe=raw)
        loss, parts = criterion(prediction, batch)
        if not torch.isfinite(loss):
            raise ValueError(f"Nonfinite loss in seed {seed}, update {step}")
        loss.backward()
        if step == 1:
            for group, keys in groups.items():
                grads = [params[key].grad for key in keys if params[key].grad is not None]
                first_grad_norms[group] = float(torch.stack([g.square().sum() for g in grads]).sum().sqrt()) if grads else None
        optimizer.step()
        losses.append(parts.tolist())
        if step % 50 == 0:
            print(f"seed={seed} step={step}/{STEPS} loss={losses[-1]}", flush=True)
    final = evaluate_checkpoint(model, raw, names, samples, ids, cats, gt, folder / "final", device)
    after = snapshot(model, groups)
    for group in groups:
        if group == "savpe":
            if before[group] != after[group] or first_grad_norms[group] is not None:
                raise ValueError("Unused visual branch was updated during text training")
        elif before[group] == after[group] or not (first_grad_norms[group] and np.isfinite(first_grad_norms[group])):
            raise ValueError(f"Failed parameter update or gradient check for {group}")
    write_json(folder / "trajectory.json", {
        "seed": seed, "loss_order": ["box", "seg", "cls", "dfl"], "steps": STEPS, "losses": losses,
        "initial_full_state_sha256": initial, "final_full_state_sha256": state_hash(model, model.state_dict()),
        "group_parameter_names": groups, "initial_groups_sha256": before, "final_groups_sha256": after,
        "first_update_gradient_l2": first_grad_norms,
    })
    return {"zero_ap_pct": zero, "final_ap_pct": final, "passes": final["bbox"] >= 70 and final["segm"] >= 60}


def run(args, out):
    if not Path(ultralytics.__file__).resolve().is_relative_to(SOURCE):
        raise RuntimeError("Expected pinned YOLOE checkout")
    started = datetime.now(UTC).isoformat()
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    device = torch.device(args.device)
    cfg = yaml.safe_load((SOURCE / "ultralytics/cfg/datasets/coco.yaml").read_text())
    cats = coco80_to_coco91_class()
    names = [cfg["names"][i] for i in range(80)]
    samples, train_ids, _, all_gt = read_archive(args.archive, cats, names, all_annotations=True)
    eligible = sorted(i for i in train_ids if len(samples[i]["boxes"]))
    ids = sorted(random.Random(42).sample(eligible, 8))
    gt = {**all_gt, "info": {"description": "COCO128-seg eight training images for same-image memory evaluation"},
          "images": [im for im in all_gt["images"] if im["id"] in ids],
          "annotations": [a for a in all_gt["annotations"] if a["image_id"] in ids]}
    if len(gt["images"]) != 8 or len(gt["annotations"]) != sum(len(samples[i]["boxes"]) for i in ids):
        raise ValueError("Expected same-image labels and boxes to agree")
    gt_path = out / "annotations.json"
    write_json(gt_path, gt)
    raw = fixed_features(names, args.encoder.resolve(), device)
    np.save(out / "raw-text.npy", raw.cpu().numpy(), allow_pickle=False)

    results = {}
    for seed in SEEDS:
        results[seed] = train_one(seed, raw, names, samples, ids, cats, gt_path, out / f"seed{seed}", device)
    initial_hashes = {json.loads((out / f"seed{s}/trajectory.json").read_text())["initial_full_state_sha256"] for s in SEEDS}
    if len(initial_hashes) != len(SEEDS):
        raise ValueError("Detector initial states were not independent")
    write_json(out / "summary.json", {
        "dataset": "COCO128-seg training subset, eight images for both training and evaluation",
        "ids": ids, "instances": len(gt["annotations"]), "classes_present": len({a["category_id"] for a in gt["annotations"]}),
        "batch": 8, "imgsz": 320, "updates": STEPS, "model_scale": "s", "precision": "FP32",
        "optimizer": {"name": "AdamW", "lr": .001, "weight_decay": .01, "betas": [.9, .999]},
        "init": "YOLOESegModel from pinned YAML; pretrained MobileCLIP text features frozen",
        "seeds": list(SEEDS), "results": results, "passed": sum(r["passes"] for r in results.values()),
        "success_criterion": "final same-image COCOeval bbox AP >= 70 and segm AP >= 60, in percentage points",
        "aggregate_final_pct": {k: {"mean": float(np.mean([r["final_ap_pct"][k] for r in results.values()])),
                                    "sample_std": float(np.std([r["final_ap_pct"][k] for r in results.values()], ddof=1))}
                                for k in ("bbox", "segm")},
        "archive_sha256": sha256(args.archive), "annotations_sha256": sha256(gt_path), "yaml_sha256": sha256(YAML),
        "raw_text_sha256": sha256(out / "raw-text.npy"), "encoder_sha256": sha256(args.encoder),
        "script_sha256": sha256(Path(__file__)), "torch": str(torch.__version__),
        "started_utc": started, "finished_utc": datetime.now(UTC).isoformat(),
        "device": torch.cuda.get_device_name(device) if device.type == "cuda" else str(device),
    })


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--archive", type=Path, default=ROOT / "data/coco128-seg.zip")
    p.add_argument("--encoder", type=Path, default=ROOT / "weights/mobileclip_blt.pt")
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--out", required=True, type=Path, help="New output directory")
    args = p.parse_args()
    if args.out.exists():
        raise FileExistsError(f"Choose a new output directory: {args.out}")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=args.out.parent, prefix=".scratch-") as tmp:
        staging = Path(tmp) / "run"
        staging.mkdir()
        run(args, staging)
        staging.rename(args.out)
