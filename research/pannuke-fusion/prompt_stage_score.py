"""Measure prompt discrimination on geometrically matched anchors."""
import gzip
import json

import numpy as np
import torch
from pycocotools import mask as coco
from scipy.special import expit
from ultralytics.utils import ops

from calibration_study import inputs
from candidate_engine import retained_candidates
from candidate_infer import THREE_SHOT, geometry
from candidate_score import auc
from experiment import Cohort, SEEDS
from model import SIZE, open_model
from prepare import EVIDENCE, file_hash, write_json
from prompt_stages import ARMS, HANDOFF, OUT, RUNS, build, forward
from score import matched_indices, rle
from switch_study import verify_supports

CONFIDENCE = (.02, .002)
NMS = .20


def stage_c_route(contrasts, estimates):
    candidates = [contrasts[f"{arm}_minus_head"] for arm in ("film", "hyperace+film")]
    if any(row["delta"][0] >= .03 and row["ci95"][0][0] > 0 for row in candidates):
        return "d" if max(a["auc"][0] for a in estimates.values()) < .60 else "e"
    film_arms = ("film", "hyperace+film", "hyperace+film+bias")
    return ("d" if all(contrasts[f"{arm}_minus_head"]["delta"][0] < .03 for arm in film_arms)
            else "inconclusive")


def ranking(pair, types):
    probability = expit(pair.astype(float))
    margins = (probability[:, 0] - probability[:, 1], (pair[:, 0] - pair[:, 1]).astype(float))
    results = [auc(m[types == 0], m[types == 1]) for m in margins]
    return [float(a) if np.isfinite(a) else None for a in results]


def detection_scores(iou, labels, category):
    pred, target = matched_indices(iou)
    correct = labels[target] == category
    tp = int(correct.sum())
    return [tp, len(iou)-tp, int((labels == category).sum())-tp,
            float(iou[pred[correct], target[correct]].sum())]


def overlaps(proto, coeff, boxes, gt):
    if not gt:
        return np.zeros((len(boxes), 0))
    areas, inter, _ = geometry(proto, coeff, (boxes * (256 / SIZE)).clamp(0, 256), gt)
    intersection = inter.T.astype(np.int32)
    union = areas[:, None] + coco.area(gt).astype(np.int32) - intersection
    return intersection / union


@torch.inference_mode()
def collect(stage, arm, seed, cohort, ground):
    checkpoint = RUNS / f"stage-{stage}" / f"{arm}-{seed}.pt"
    record = json.loads((OUT / f"stage-{stage}/training/{arm}-{seed}.json").read_text())
    assert file_hash(checkpoint) == record["checkpoint_sha256"]
    model, head, fusion, bias = build(arm, seed)
    state = torch.load(checkpoint, map_location="cuda", weights_only=True)
    head.load_state_dict(state["head"])
    fusion.load_state_dict(state["fusion"])
    if bias is not None:
        bias.load_state_dict(state["bias"])
    neck = None
    if "neck" in state:
        from prompt_neck import NeckCohort, neck_layer
        neck_layer(model).load_state_dict(state["neck"])
        neck = NeckCohort(cohort, cohort.prompt_split)
    result = dict(checkpoint_sha256=record["checkpoint_sha256"])
    if stage != "c":
        result["tiles"] = measure(arm, model, head, fusion, bias, cohort, ground, neck)
        return result
    path = OUT / "stage-c" / "validation" / f"{arm}-{seed}.jsonl.gz"
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_suffix(".partial")
    with partial.open("wb") as file, gzip.GzipFile(filename="", fileobj=file, mode="wb", mtime=0) as stream:
        def archive(row):
            stream.write((json.dumps(row, separators=(",", ":"), allow_nan=False) + "\n").encode())
        result["tiles"] = measure(arm, model, head, fusion, bias, cohort, ground, neck,
                                  condition_film=False, archive=archive)
    partial.replace(path)
    result.update(validation_sha256=file_hash(path), inference_film_enabled=False)
    verify_stage_c_predictions(path, result, ground)
    return result


@torch.inference_mode()
def measure(arm, model, head, fusion, bias, cohort, ground, neck=None, *, ranking_only=False,
            condition_film=True, archive=None):
    head.eval()
    prompts = cohort.prompts if neck is None else neck.prompts(model)
    ids = list(ground)
    rows = []
    conditioned = condition_film and "film" in arm
    for start in range(0, len(ids), 4):
        keys = ids[start:start+4]
        features = cohort.features_for(keys) if neck is None else neck.features_for(keys, model)
        if bias is None and not conditioned:
            head.nc = len(THREE_SHOT)
            pe = prompts[THREE_SHOT][None].expand(len(keys), -1, -1)
            decoded, (raw, _, proto) = forward(head, fusion, bias, features, pe, condition_film=condition_film)
            scores = torch.cat([level[:, 4*head.reg_max:].flatten(2) for level in raw], 2)
            outputs = [(decoded[:, :4], decoded[:, 4+len(THREE_SHOT):], proto, scores[:, j])
                       for j in range(len(THREE_SHOT))]
        else:
            head.nc = 1
            outputs = []
            for col in THREE_SHOT:
                pe = prompts[col:col+1][None].expand(len(keys), -1, -1)
                decoded, (raw, _, proto) = forward(head, fusion, bias, features, pe, condition_film=condition_film)
                scores = torch.cat([level[:, 4*head.reg_max:].flatten(2) for level in raw], 2)
                outputs.append((decoded[:, :4], decoded[:, 5:], proto, scores[:, 0]))
        for i, key in enumerate(keys):
            labels, gt = ground[key]
            by_bank = []
            fixed_iou = None
            for b in range(3):
                logits, boxes_pair, ious = [], [], []
                views = outputs[b*2:b*2+2]
                for boxes, coeff, proto, z in views:
                    xyxy = ops.xywh2xyxy(boxes[i].T)
                    if conditioned or fixed_iou is None:
                        iou = overlaps(proto[i], coeff[i].T, xyxy, gt)
                        if not conditioned:
                            fixed_iou = iou
                    else:
                        iou = fixed_iou
                    logits.append(z[i].float().cpu().numpy())
                    boxes_pair.append(xyxy.cpu().numpy())
                    ious.append(iou)
                # Match by geometry before sorting by type. FiLM can move the masks,
                # so use the best geometrical support across the two paired views.
                anchors, targets = matched_indices(np.maximum(*ious))
                pair = np.stack(logits, axis=1)
                aucs = ranking(pair[anchors], labels[targets])
                scores, detections = [], []
                for c in range(0 if ranking_only else 2):
                    keep = retained_candidates(boxes_pair[c], expit(pair[:, c]), CONFIDENCE[c], NMS, 150)[1]
                    scores.append(detection_scores(ious[c][keep], labels, c))
                    if archive is not None:
                        boxes, coeff, proto, _ = views[c]
                        xyxy = ops.xywh2xyxy(boxes[i, :, keep].T)
                        xyxy = (xyxy * (256 / SIZE)).clamp(0, 256)
                        if len(keep):
                            masks = ops.process_mask_native(proto[i], coeff[i, :, keep].T, xyxy, (256, 256))
                            encoded = coco.encode(np.asfortranarray(masks.byte().cpu().numpy().transpose(1, 2, 0)))
                        else:
                            encoded = []
                        detections.append([[int(a), float(pair[a, c]), m["counts"].decode()]
                                           for a, m in zip(keep, encoded, strict=True)])
                if archive is not None:
                    archive(dict(tile=key, bank=b+1, matched_anchors=anchors.tolist(), gt_indices=targets.tolist(),
                                 paired_logits=pair[anchors].tolist(), detections=detections))
                by_bank.append(dict(auc=aucs,
                                    matched=np.bincount(labels[targets], minlength=2).tolist(),
                                    detection=scores))
            rows.append(dict(id=key, banks=by_bank))
    return rows


def verify_stage_c_predictions(path, saved, ground):
    assert saved["inference_film_enabled"] is False and saved["validation_sha256"] == file_hash(path)
    expected = {(r["id"], b): value for r in saved["tiles"] for b, value in enumerate(r["banks"], 1)}
    with gzip.open(path, "rt") as stream:
        for row in map(json.loads, stream):
            tile, bank = row["tile"], row["bank"]
            metrics = expected.pop((tile, bank))
            labels, gt = ground[tile]
            indices = np.asarray(row["gt_indices"], dtype=int)
            assert len(indices) == len(set(row["matched_anchors"])) == len(set(indices))
            logits = np.asarray(row["paired_logits"], dtype=np.float32).reshape(-1, 2)
            assert ranking(logits, labels[indices]) == metrics["auc"]
            for c, detections in enumerate(row["detections"]):
                masks = [rle(x[2]) for x in detections]
                iou = np.asarray(coco.iou(masks, gt, [0]*len(gt))).reshape(len(masks), len(gt))
                np.testing.assert_allclose(detection_scores(iou, labels, c), metrics["detection"][c],
                                           atol=1e-12, rtol=0)
    assert not expected



def validation(model, unfrozen):
    from prompt_neck import NeckCohort

    split, labels = inputs()
    query = split["parts"]["calibration"]
    verify_supports(split["banks"], split["supports"])
    spec = dict(tiles=query, banks=split["banks"])
    cohort = Cohort(open_model(), spec, [1])
    neck = NeckCohort(cohort, spec) if unfrozen else None
    ground = {r["id"]: labels[r["id"]] for r in query}

    def check(arm, head, fusion, bias):
        rows = measure(arm, model, head, fusion, bias, cohort, ground, neck, ranking_only=True)
        value = np.nanmean(auc_tensor([dict(tiles=rows)])[0, :, :, 0], axis=0).mean()
        assert np.isfinite(value)
        return float(value)
    return check


def auc_tensor(records):
    return np.array([[[[np.nan if a is None else a for a in b["auc"]] for b in t["banks"]]
                      for t in run["tiles"]] for run in records], dtype=float)


def contrast(control, experimental, weights):
    # Same tiles and eligibility in both arms for every seed/bank stratum.
    usable = np.isfinite(control) & np.isfinite(experimental)
    delta = np.where(usable, experimental-control, 0)
    sums = np.einsum("rt,stbm->rsbm", weights, delta, optimize=True)
    denom = np.einsum("rt,stbm->rsbm", weights, usable, optimize=True)
    if not np.all(denom):
        raise ValueError("At least one paired bootstrap draw lacks an eligible tile")
    distribution = (sums / denom).mean(axis=(1, 2))
    group = delta.sum(1) / usable.sum(1)
    return dict(delta=group.mean(axis=(0, 1)).tolist(), ci95=np.quantile(distribution, [.025, .975], axis=0).T.tolist(),
                paired_tiles=usable[:, :, :, 0].sum(1).tolist(), groups=group.tolist())


def evaluate(stage, *, replay=False):
    split, labels = inputs()
    query = split["parts"]["test"]
    if not replay:
        verify_supports(split["banks"], split["supports"])
        spec = dict(tiles=query, banks=split["banks"])
        cohort = Cohort(open_model(), spec, [2])
        cohort.prompt_split = spec
    ground = {r["id"]: labels[r["id"]] for r in query}
    out = OUT / f"stage-{stage}"
    seeds = SEEDS
    records, estimates = {}, {}
    for arm in ARMS[stage]:
        records[arm] = []
        for seed in seeds:
            path = out / "predictions" / f"{arm}-{seed}.json"
            if replay or path.is_file():
                saved = json.loads(path.read_text())
                training = json.loads((out / "training" / f"{arm}-{seed}.json").read_text())
                if saved["checkpoint_sha256"] != training["checkpoint_sha256"]:
                    raise ValueError(f"Stale prediction: {path}")
                if not replay:
                    checkpoint = RUNS / f"stage-{stage}" / f"{arm}-{seed}.pt"
                    assert saved["checkpoint_sha256"] == file_hash(checkpoint)
            else:
                saved = collect(stage, arm, seed, cohort, ground)
                write_json(path, saved)
            if stage == "c" and replay:
                verify_stage_c_predictions(out / "validation" / f"{arm}-{seed}.jsonl.gz", saved, ground)
            assert [r["id"] for r in saved["tiles"]] == list(ground)
            records[arm].append(saved)
            print(stage, arm, seed, "evaluation complete", flush=True)
        aucs = auc_tensor(records[arm])
        counts = np.array([[[b["detection"] for b in t["banks"]] for t in run["tiles"]]
                           for run in records[arm]]).sum(axis=1)
        tp, fp, fn, qiou = np.moveaxis(counts, -1, 0)
        denom = tp + .5*(fp+fn)
        estimates[arm] = dict(auc_groups=np.nanmean(aucs, axis=1).tolist(),
                              auc=np.nanmean(aucs, axis=1).mean(axis=(0,1)).tolist(),
                              f1=(tp/denom).mean(axis=(0,1)).tolist(),
                              pq=(qiou/denom).mean(axis=(0,1)).tolist())
    pairs = {
        "b": [("head", "head+bias", .01), ("head+bias", "hyperace+bias", .01)],
        "c": [("head", "film", .03), ("head", "hyperace+film", .03),
              ("head", "hyperace+film+bias", .03), ("film", "hyperace+film", .01),
              ("hyperace+film", "hyperace+film+bias", .01)],
        "d": [("head+bias", "head+bias+unfreeze", .01)],
    }[stage]
    draws = np.random.default_rng(20261203).integers(len(ground), size=(5000, len(ground)))
    weights = np.stack([np.bincount(x, minlength=len(ground)) for x in draws])
    contrasts = {}
    for left, right, minimum in pairs:
        contrasts[f"{right}_minus_{left}"] = contrast(auc_tensor(records[left]), auc_tensor(records[right]), weights)
        contrasts[f"{right}_minus_{left}"]["minimum_delta"] = minimum
    primary = next(iter(contrasts.values()))
    if stage == "b":
        route = "c" if primary["delta"][0] >= .01 and primary["ci95"][0][0] > 0 else (
            "d" if primary["delta"][0] < .01 else "inconclusive")
    elif stage == "c":
        route = stage_c_route(contrasts, estimates)
    else:
        route = "stop"
    source = EVIDENCE / "score-calibration/split.json"
    report = dict(images=len(ground), fold=2, reused_development_images=True,
        source_sha256=file_hash(source), auc_order=["within_tile_probability_margin", "within_tile_logit_margin"],
        seeds=list(seeds), banks=[1, 2, 3], estimates=estimates, contrasts=contrasts, next_stage=route)
    if stage == "c":
        report.update(handoff_sha256=file_hash(HANDOFF), inference_film_enabled=False)
    if replay:
        assert report == json.loads((out / "results.json").read_text())
    else:
        write_json(out / "results.json", report)
    print(stage, "next", route, json.dumps(primary), flush=True)
