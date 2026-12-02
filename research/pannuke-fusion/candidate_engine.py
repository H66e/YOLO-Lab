"""Evaluate parameter edits on archived mask intersections and frozen model scores."""
import hashlib
import json
import math
import os
import re
import tempfile
import threading
from datetime import datetime, timezone
from functools import lru_cache

import numpy as np
import torch
from pycocotools import mask as coco
from torchvision.ops import nms

from candidate_score import OUT, auc
from prepare import ROOT, file_hash
from score import matched_indices
from switch_score import load_inputs

RUNS = ROOT/"runs/candidate-evaluation"
DEFAULT = dict(model="hyperace", seed=17, bank=1, shots=3, confidence=.05, mask_iou=.5,
               nms_iou=.5, max_det=150, ranking="probability")
OPTIONS = dict(model=("hyperace","head"), seed=(17,31), bank=(1,2,3), shots=(1,3), ranking=("probability","logit"))
VERSION = 1


def parameters(values):
    if not isinstance(values, dict) or set(values) - {"confidence_epithelial"} != set(DEFAULT):
        raise ValueError("参数字段不完整或含未知字段")
    p = values.copy()
    for k, choices in OPTIONS.items():
        if type(p[k]) is not type(choices[0]) or p[k] not in choices:
            raise ValueError(f"无效的 {k}")
    for k in ("confidence", "mask_iou", "nms_iou", *(("confidence_epithelial",) if "confidence_epithelial" in p else ())):
        v = p[k]
        if type(v) not in (float,int) or not math.isfinite(v) or not 0 <= v <= 1:
            raise ValueError(f"{k} 必须在 0 和 1 之间")
        p[k] = float(v)
    if type(p["max_det"]) is not int or not 1 <= p["max_det"] <= 3024:
        raise ValueError("max_det 必须是 1 到 3024 的整数")
    return p


def retained_candidates(boxes, scores, confidence, nms_iou, max_det):
    accepted = np.flatnonzero(scores > confidence)
    kept = nms(torch.from_numpy(boxes[accepted]), torch.from_numpy(scores[accepted]), nms_iou).numpy()[:max_det]
    return accepted, accepted[kept]


def one_tile(p, boxes, prob, logits, iou, labels):
    """Return per-nucleus coverage and one-to-one readouts for the two prompts."""
    cutoff = p["mask_iou"]
    sufficient = iou > cutoff
    candidate, gt_index = matched_indices(iou, cutoff)
    score = prob if p["ranking"] == "probability" else logits
    margins = score[candidate,0].astype(float)-score[candidate,1].astype(float)
    types = labels[gt_index]
    tile_auc = auc(margins[types == 0], margins[types == 1])
    classes = []
    for c in range(2):
        target = labels == c
        threshold = p.get("confidence_epithelial", p["confidence"]) if c == 1 else p["confidence"]
        accepted, retained = retained_candidates(boxes, prob[:,c], threshold, p["nms_iou"], p["max_det"])
        _, gt = matched_indices(iou[retained], cutoff)
        hits = np.zeros(len(labels), bool)
        hits[gt] = True
        classes.append(dict(gt=int(target.sum()), raw=int(sufficient[:,target].any(0).sum()),
                            gate=int(sufficient[accepted][:,target].any(0).sum()),
                            final=int(sufficient[retained][:,target].any(0).sum()),
                            detections=len(retained), tp=int(hits[target].sum()),
                            hits="".join("1" if v else "0" for v in hits[target])))
    return dict(classes=classes, auc=float(tile_auc) if np.isfinite(tile_auc) else None)


def summarize(tiles):
    result = []
    for c in range(2):
        data = [tile["classes"][c] for tile in tiles.values()]
        totals = {k:sum(d[k] for d in data) for k in ("gt","raw","gate","final","detections","tp")}
        gt, pred, tp = totals["gt"], totals["detections"], totals["tp"]
        result.append(dict(**totals, raw_rate=totals["raw"]/gt, gate_rate=totals["gate"]/gt,
                           final_rate=totals["final"]/gt, precision=tp/pred if pred else None,
                           recall=tp/gt, f1=2*tp/(gt+pred)))
    aucs = [tile["auc"] for tile in tiles.values() if tile["auc"] is not None]
    return dict(classes=result, auc=float(np.mean(aucs)) if aucs else None, eligible=len(aucs), tiles=len(tiles))


class Engine:
    def __init__(self):
        self.ground, _ = load_inputs()
        self.manifest = json.loads((RUNS/"cache/manifest.json").read_text())
        self.provenance = json.loads((OUT/"inference.json").read_text())
        if self.manifest["source"] != file_hash(OUT/"inference.json"):
            raise ValueError("本地缓存需要用 candidate_cache.py 更新")
        self.history = RUNS/"experiments"
        self.history.mkdir(parents=True, exist_ok=True)
        self.lock = threading.Lock()

    @lru_cache(maxsize=2)
    def arrays(self, name):
        dense = RUNS/"cache"/(name+".npz")
        geometry = OUT/(name+".npz")
        if (file_hash(dense) != self.manifest["artifacts"][name] or
                file_hash(geometry) != self.provenance["runs"][name]["evidence_sha256"]):
            raise ValueError("候选或模型分数缓存的 SHA-256 不匹配")
        with np.load(dense) as d, np.load(geometry) as g:
            assert list(self.ground) == d["ids"].tolist() == g["ids"].tolist()
            return {k:d[k] for k in ("box","probability","logit")} | {k:g[k] for k in ("gt_offsets","intersection","area")}

    def evaluate(self, p):
        name = f"{p['model']}-{p['seed']}"
        digest = self.manifest["artifacts"][name]
        key = hashlib.sha256(json.dumps([VERSION,self.manifest["source"],digest,p],sort_keys=True).encode()).hexdigest()[:16]
        path = self.history/(key+".json")
        if path.exists():
            return json.loads(path.read_text())
        arrays = self.arrays(name)
        columns = [self.manifest["queries"].index([p["bank"]-1,p["shots"],c]) for c in (1,4)]
        tiles = {}
        for i,(tile,(labels,gt)) in enumerate(self.ground.items()):
            start, end = arrays["gt_offsets"][i:i+2]
            inter = arrays["intersection"][start:end].astype(np.int32)
            iou = (inter/(coco.area(gt).astype(np.int32)[:,None]+arrays["area"][i]-inter)).T
            tiles[tile] = one_tile(p, arrays["box"][i], arrays["probability"][i][:,columns],
                                   arrays["logit"][i][:,columns], iou, labels)
        output = dict(id=key, created=datetime.now(timezone.utc).isoformat(), schema=VERSION, parameters=p,
                      source_sha256=self.manifest["source"], cache_sha256=digest,
                      checkpoint_sha256=self.provenance["runs"][name]["checkpoint_sha256"],
                      summary=summarize(tiles), tiles=tiles)
        with tempfile.NamedTemporaryFile("w", dir=self.history, suffix=".partial", delete=False) as stream:
            temporary = stream.name
            json.dump(output, stream, separators=(",", ":"), allow_nan=False)
            stream.write("\n")
        os.replace(temporary, path)
        return output

    def run(self, values):
        p = parameters(values)
        baseline = DEFAULT | {k:p[k] for k in ("model","seed","bank","shots")}
        with self.lock:
            ref = self.evaluate(baseline)
            result = self.evaluate(p) if p != baseline else ref
        return self.response(result, ref)

    @staticmethod
    def response(result, baseline):
        return {k:result[k] for k in ("id","created","parameters","summary")} | {
            "baseline":{"id":baseline["id"], "summary":baseline["summary"], "parameters":baseline["parameters"]},
            "tiles":list(result["tiles"])}

    def get(self, key):
        if not re.fullmatch(r"[a-f0-9]{16}",key):
            raise FileNotFoundError
        return json.loads((self.history/(key+".json")).read_text())

    def recent(self):
        records = []
        for path in sorted(self.history.glob("*.json"), key=lambda p:p.stat().st_mtime_ns, reverse=True):
            run = self.get(path.stem)
            records.append({k:run[k] for k in ("id","created","parameters","summary")})
        return records


def main():
    import argparse
    from pathlib import Path
    from prepare import write_json

    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--parameters", type=Path, help="Parameter JSON or a previously exported full run")
    source.add_argument("--replay", help="Load the parameters of a locally saved run ID")
    for name, default in DEFAULT.items():
        parser.add_argument("--" + name.replace("_", "-"), type=type(default), choices=OPTIONS.get(name))
    parser.add_argument("--confidence-epithelial", type=float)
    parser.add_argument("--output", type=Path, help="Write the full per-tile JSON to this path")
    args = parser.parse_args()
    torch.set_num_threads(1)
    engine = Engine()
    config = DEFAULT.copy()
    if args.parameters:
        loaded = json.loads(args.parameters.read_text())
        config = loaded.get("parameters", loaded)
    if args.replay:
        config = engine.get(args.replay)["parameters"]
    config = config | {k: v for k, v in vars(args).items()
                       if k in {*DEFAULT, "confidence_epithelial"} and v is not None}
    result = engine.run(config)
    if args.output:
        write_json(args.output, engine.get(result["id"]))
    print(json.dumps({k: result[k] for k in ("id", "parameters", "summary")}, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
