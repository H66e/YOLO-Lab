"""Train the three controlled heads, calibrate on fold 2, then score fold 3."""
import argparse
import gzip
import hashlib
import json
import platform
import random
import sys
import time

import cv2
import numpy as np
import torch
from pycocotools import mask as coco
from torch.nn import functional as F
from ultralytics.data.augment import LetterBox
from ultralytics.models.yolo.yoloe.predict_vp import YOLOEVPSegPredictor
from ultralytics.utils import ops
from ultralytics.utils.loss import v8SegmentationLoss

from model import E, SIZE, adapter, open_model, parameters, pyramid
from prepare import DATA, EVIDENCE, ROOT, TYPES, file_hash, write_json

sys.path.insert(0, str(E / "scripts"))
from compare_prompts import encode_reference_box

ARMS = ("head", "conv", "hyperace")
SEEDS = (17, 31)
SHOTS = (1, 3)
RUNS = ROOT / "runs"
# Column order of the prompt score matrix used at inference.
QUERIES = [(b, s, c) for b in range(3) for s in SHOTS for c in TYPES]


class Cohort:
    def __init__(self, model, split, folds):
        self.features = {}
        self.labels = {}
        self.ids = {}
        self.rows = {r["id"]: r for r in split["tiles"]}
        reserved = {ref["id"] for bank in split["banks"] for group in bank for ref in group}
        for fold in folds:
            self.ids[fold] = [k for k, row in self.rows.items() if row["fold"] == fold and k not in reserved]
            for key in self.ids[fold]:
                bgr = cv2.imread(str(DATA / f"{key}.png"))
                rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                assert hashlib.sha256(rgb.tobytes()).hexdigest() == self.rows[key]["rgb_sha256"]
                img = cv2.resize(rgb, (SIZE, SIZE), interpolation=cv2.INTER_LINEAR)
                tensor = torch.from_numpy(img).permute(2, 0, 1)[None].cuda().float() / 255
                self.features[key] = [x[0].cpu() for x in pyramid(model, tensor)]
                if fold == 1:
                    path = DATA / f"{key}.json"
                    assert file_hash(path) == self.rows[key]["labels_sha256"]
                    instances = json.loads(path.read_text())
                    for category in TYPES:
                        boxes, masks = [], []
                        for obj in instances:
                            if obj["type"] == category:
                                x, y, w, h = obj["box"]
                                boxes.append([(x + w/2)/256, (y + h/2)/256, w/256, h/256])
                                raw = coco.decode({"size": [256, 256], "counts": obj["rle"]})
                                masks.append(cv2.resize(raw, (SIZE//4, SIZE//4), interpolation=cv2.INTER_NEAREST))
                        self.labels[key, category] = (
                            torch.tensor(boxes, dtype=torch.float32).reshape(-1, 4),
                            torch.from_numpy(np.asarray(masks, np.uint8).reshape(-1, SIZE//4, SIZE//4)))
        self.prompts = self.encode(model, split)

    @staticmethod
    @torch.no_grad()
    def encode(model, split):
        predictor = YOLOEVPSegPredictor(overrides={"verbose": False, "save": False})
        letterbox = LetterBox((SIZE, SIZE), auto=False)
        groups = {}
        for b, bank in enumerate(split["banks"]):
            for category, refs in zip(TYPES, bank):
                vectors = []
                for ref in refs:
                    x, y, w, h = ref["box"]
                    spec = dict(size_wh=[256, 256], box_xywh_normalized=[(x+w/2)/256, (y+h/2)/256, w/256, h/256])
                    vec, _ = encode_reference_box(model, predictor, DATA / (ref["id"] + ".png"), spec, letterbox, "cuda")
                    vectors.append(vec.reshape(-1))
                for shots in SHOTS:
                    groups[b, shots, category] = F.normalize(torch.stack(vectors[:shots]).mean(0), dim=0)
        return torch.stack([groups[k] for k in QUERIES]).detach()

    def features_for(self, ids):
        return [torch.stack([self.features[key][i] for key in ids]).cuda() for i in range(3)]

    def train_batch(self, ids, rng, *, return_indices=False):
        boxes, masks, indices, prompts = [], [], [], []
        for key in ids:
            bank, shots = rng.randrange(3), rng.choice(SHOTS)
            for category in TYPES:
                box, mask = self.labels[key, category]
                indices.append(torch.full((len(box),), len(prompts)))
                boxes.append(box)
                masks.append(mask)
                prompts.append(QUERIES.index((bank, shots, category)))
        idx = torch.cat(indices).cuda()
        batch = dict(batch_idx=idx, cls=torch.zeros_like(idx), masks=torch.cat(masks).cuda(),
                     bboxes=torch.cat(boxes).cuda())
        if return_indices:
            return batch, prompts
        return batch, self.prompts[prompts, None, :]


def tag(arm, seed):
    return f"{arm}-{seed}"


def fit(arm, seed, cohort, learning_rate, evidence, runs, smoke=False, *, enable_film=False):
    torch.manual_seed(seed)
    rng = random.Random(seed)
    model = open_model()
    head = model.model[-1]
    fusion = adapter(arm, model, enable_film=enable_film)
    ids = cohort.ids[1][:8] if smoke else cohort.ids[1]
    features = cohort.features_for(ids[:1])
    with torch.no_grad():
        pe = cohort.prompts[:1][None]  # (1, 1, 512) — single prompt, works as FiLM input
        before = head(features.copy(), pe)
        after = head(fusion(features, pe).copy(), pe)
        error = max((before[0] - after[0]).abs().max().item(),
                    (before[1][-1] - after[1][-1]).abs().max().item())
        assert error == 0, "Adapter changed initial decoded predictions"
    optimizer = torch.optim.AdamW([p for group in (head, fusion) for p in group.parameters() if p.requires_grad],
                                  lr=learning_rate, weight_decay=0.01)
    loss_fn = v8SegmentationLoss(model)
    head.training = True
    history = []
    started = time.monotonic()
    for epoch in range(1, (2 if smoke else 10) + 1):
        order = list(ids)
        rng.shuffle(order)
        losses = []
        for start in range(0, len(order), 8):
            keys = order[start:start+8]
            batch, prompts = cohort.train_batch(keys, rng)
            # prompts: (B×2, 1, 512) — one prompt per cell type for each of B keys
            # Expand features from (B, c, h, w) to (B×2, c, h, w) BEFORE fusion
            features = cohort.features_for(keys)
            if enable_film:
                levels = fusion([x.repeat_interleave(2, dim=0) for x in features], prompts)
            else:
                levels = [x.repeat_interleave(2, dim=0) for x in fusion(features)]
            optimizer.zero_grad(set_to_none=True)
            loss, parts = loss_fn(head(levels, prompts), batch)
            if not torch.isfinite(loss):
                raise ValueError(f"Nonfinite loss {arm}/{seed}/{epoch}")
            loss.backward()
            optimizer.step()
            losses.append(parts.detach().cpu().tolist())
        history.append(dict(epoch=epoch, mean_box_seg_cls_dfl=np.mean(losses, axis=0).tolist(), steps=len(losses)))
        print(arm, seed, epoch, history[-1]["mean_box_seg_cls_dfl"], flush=True)
    record = dict(arm=arm, seed=seed, learning_rate=learning_rate, head_parameters=parameters(head), adapter_parameters=parameters(fusion),
                  initial_max_abs_error=error, history=history, seconds=time.monotonic()-started,
                  gates=fusion.gates.detach().tolist() if hasattr(fusion, "gates") else [])
    if smoke:
        write_json(evidence / "smoke.json", record)
    else:
        path = runs / (tag(arm, seed) + ".pt")
        torch.save(dict(head=head.state_dict(), fusion=fusion.state_dict()), path)
        write_json(evidence / "training" / (tag(arm, seed) + ".json"), record)
    return model, fusion


@torch.no_grad()
def predict(model, fusion, cohort, ids, threshold, path):
    head = model.model[-1].eval()
    head.nc = len(QUERIES)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".partial")
    with tmp.open("wb") as raw, gzip.GzipFile(filename="", mode="wb", fileobj=raw, mtime=0) as out:
        for start in range(0, len(ids), 4):
            keys = ids[start:start+4]
            # Inference: fusion receives features (B, c, h, w) with no batch doubling
            # prompts expanded to (B, 12, 512) for all query types
            levels = fusion(cohort.features_for(keys), None)
            decoded, (_, _, proto) = head(levels, cohort.prompts[None].expand(len(keys), -1, -1))
            for j, (bank, shots, category) in enumerate(QUERIES):
                one = torch.cat([decoded[:, :4], decoded[:, 4+j:5+j], decoded[:, 4+len(QUERIES):]], 1)
                detections = ops.non_max_suppression(one, threshold, 0.5, nc=1, max_det=150)
                for i, det in enumerate(detections):
                    masks = []
                    for part in det.split(32):
                        if len(part):
                            xyxy = (part[:, :4] * (256 / SIZE)).clamp(0, 256)
                            segment = ops.process_mask_native(proto[i], part[:, 6:], xyxy, (256, 256))
                            for score, mask in zip(part[:, 4].tolist(), segment.byte().cpu().numpy()):
                                masks.append([score, coco.encode(np.asfortranarray(mask))["counts"].decode()])
                    row = [keys[i], bank, shots, category, masks]
                    out.write((json.dumps(row, separators=(",", ":"))+"\n").encode())
    tmp.replace(path)
    head.nc = 1


def main():
    from score import calibrate

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("smoke", "fit", "test"))
    parser.add_argument("--arm", choices=ARMS)
    parser.add_argument("--seed", type=int, choices=SEEDS)
    parser.add_argument("--lower-lr", action="store_true", help="Run the registered 0.0001 sensitivity comparison")
    args = parser.parse_args()
    evidence = EVIDENCE / "lower-lr" if args.lower_lr else EVIDENCE
    runs = RUNS / "lower-lr" if args.lower_lr else RUNS
    lr = 0.0001 if args.lower_lr else 0.001
    torch.set_num_threads(2)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    split = json.loads((EVIDENCE / "split.json").read_text())
    folds = {"smoke": [1], "fit": [1, 2], "test": [3]}[args.stage]
    runs.mkdir(parents=True, exist_ok=True)
    tasks = [(a, s) for a in ARMS for s in SEEDS]
    if args.stage == "test":
        for root in (EVIDENCE, EVIDENCE / "lower-lr"):
            for a, s in tasks:
                if not (root / "calibration" / (tag(a,s)+".json")).is_file():
                    raise ValueError("Calibrate both learning rates and every comparator before opening fold 3")
    cohort = Cohort(open_model(), split, folds)
    if args.stage == "fit":
        pe = cohort.prompts
        assert pe.shape == (12, 512) and torch.allclose(pe.norm(dim=1), torch.ones(12, device=pe.device), atol=1e-5)
        write_json(EVIDENCE / "prompt_audit.json", dict(order=QUERIES, cosine=(pe @ pe.T).cpu().tolist()))
        write_json(EVIDENCE / "environment.json", dict(python=platform.python_version(), torch=torch.__version__,
                   cuda=torch.version.cuda, gpu=torch.cuda.get_device_name(), input=SIZE,
                   yoloe_weight_sha256=file_hash(E / "weights/yoloe-v8s-seg.pt")))
    if args.stage == "smoke":
        fit("hyperace", 17, cohort, lr, evidence, runs, smoke=True)
        return
    for arm, seed in tasks:
        if (args.arm and args.arm != arm) or (args.seed and args.seed != seed):
            continue
        name = tag(arm, seed)
        cal = evidence / "calibration" / (name+".json")
        if args.stage == "fit":
            model, fusion = fit(arm, seed, cohort, lr, evidence, runs)
            val = evidence / "validation" / (name+".jsonl.gz")
            predict(model, fusion, cohort, cohort.ids[2], 0.05, val)
            calibration = calibrate(val, cohort.ids[2])
            calibration["validation_sha256"] = file_hash(val)
            calibration["checkpoint_sha256"] = file_hash(runs / (name+".pt"))
            calibration["split_sha256"] = file_hash(EVIDENCE / "split.json")
            write_json(cal, calibration)
        else:
            model = open_model()
            fusion = adapter(arm, model)
            saved = json.loads(cal.read_text())
            if (saved["checkpoint_sha256"] != file_hash(runs / (name+".pt"))
                    or saved["split_sha256"] != file_hash(EVIDENCE / "split.json")):
                raise ValueError("Inputs changed after calibration")
            state = torch.load(runs / (name+".pt"), map_location="cuda", weights_only=True)
            model.model[-1].load_state_dict(state["head"])
            fusion.load_state_dict(state["fusion"])
            threshold = saved["threshold"]
            predict(model, fusion, cohort, cohort.ids[3], threshold, evidence / "predictions" / (name+".jsonl.gz"))


if __name__ == "__main__":
    main()
