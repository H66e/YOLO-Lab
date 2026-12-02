"""Replay instance matching, calibration, prompt controls and paired tile intervals."""
import argparse
import gzip
import json
from functools import lru_cache

import numpy as np
from pycocotools import mask as coco
from scipy.optimize import linear_sum_assignment

from prepare import DATA, EVIDENCE, NAMES, TYPES, file_hash, write_json

GRID = (0.05, 0.10, 0.20, 0.35, 0.50)
ARMS = ("head", "conv", "hyperace")
SEEDS = (17, 31)
COMPONENTS = ["tp", "fp", "fn", "sum_iou", "absolute_count_error", "tiles"]


def rle(counts):
    return {"size": [256, 256], "counts": counts.encode()}


@lru_cache(maxsize=512)
def truth(key, category):
    labels = json.loads((DATA / f"{key}.json").read_text())
    return [rle(x["rle"]) for x in labels if x["type"] == category]


def matched_indices(ious, threshold=0.5):
    if not ious.size:
        return np.empty(0, dtype=int), np.empty(0, dtype=int)
    valid = ious > threshold
    # Maximize cardinality first, then IoU among the admissible matchings.
    rewards = valid * (min(ious.shape) + 1 + ious)
    i, j = linear_sum_assignment(rewards, maximize=True)
    return i[valid[i, j]], j[valid[i, j]]


def match(ious, n_pred, n_gt):
    pairs = ious[matched_indices(ious)] if n_pred and n_gt else np.empty(0)
    tp = len(pairs)
    return [tp, n_pred-tp, n_gt-tp, float(pairs.sum()), abs(n_gt-n_pred), 1]


def metrics(sums):
    tp, fp, fn, quality, error, count = np.moveaxis(np.asarray(sums), -1, 0)
    denom = tp + 0.5*(fp+fn)
    def divide(x, y):
        return np.divide(x, y, out=np.zeros_like(x, dtype=float), where=y>0)
    return dict(pq=divide(quality, denom), f1=divide(tp, denom), matched_iou=divide(quality, tp),
                count_mae=divide(error, count), recall=divide(tp, tp+fn))


def read_predictions(path, ids, grids, both):
    # threshold x correct/swapped x bank x shots x type x tile x additive statistics
    tensor = np.zeros((len(grids), 2 if both else 1, 3, 2, 2, len(ids), 6))
    positions = {k: i for i, k in enumerate(ids)}
    seen = set()
    with gzip.open(path, "rt") as f:
        for line in f:
            key, bank, shots, category, detections = json.loads(line)
            identity = (key, bank, shots, category)
            assert identity not in seen and bank in range(3) and shots in (1, 3) and key in positions
            seen.add(identity)
            pred = [rle(item[1]) for item in detections]
            scores = np.array([item[0] for item in detections])
            assert np.isfinite(scores).all()
            for swap in range(tensor.shape[1]):
                c = TYPES.index(category) ^ swap
                gt = truth(key, TYPES[c])
                ious = np.array(coco.iou(pred, gt, [0]*len(gt))).reshape(len(pred), len(gt))
                for t, threshold in enumerate(grids):
                    keep = scores >= threshold
                    tensor[t, swap, bank, shots//2, c, positions[key]] = match(ious[keep], keep.sum(), len(gt))
    assert len(seen) == len(ids)*12
    return tensor


def calibrate(path, ids):
    tensor = read_predictions(path, ids, GRID, False)[:, 0, :, 1]
    values = metrics(tensor.sum(axis=-2))["pq"].mean(axis=(1, 2))
    best = max(range(len(GRID)), key=lambda i: (values[i], GRID[i]))
    return dict(threshold=GRID[best], grid=list(GRID), macro_pq=values.tolist(), tiles=len(ids))


def score_fold(base):
    split = json.loads((EVIDENCE / "split.json").read_text())
    rows = [r for r in split["tiles"] if r["fold"] == 3]
    ids = [r["id"] for r in rows]
    for row in rows:
        assert file_hash(DATA / (row["id"]+".json")) == row["labels_sha256"]
    arrays = {}
    for arm in ARMS:
        for seed in SEEDS:
            name = f"{arm}-{seed}"
            path = base / "predictions" / (name+".jsonl.gz")
            threshold = json.loads((base / "calibration" / (name+".json")).read_text())["threshold"]
            arrays[name] = read_predictions(path, ids, [threshold], True)[0]
    np.savez_compressed(base / "tile_scores.npz", ids=np.array(ids), components=np.array(COMPONENTS), **arrays)


def report(base):
    split = json.loads((EVIDENCE / "split.json").read_text())
    loaded = np.load(base / "tile_scores.npz")
    ids = loaded["ids"].tolist()
    rows = {r["id"]: r for r in split["tiles"] if r["fold"] == 3}
    assert ids == list(rows)
    mixed = np.array([min(rows[k]["counts"]) > 0 for k in ids])
    estimates, boot, table = {}, {}, {}
    rng = np.random.default_rng(20261202)
    draws = rng.integers(0, len(ids), size=(2000, len(ids)))
    multiplicity = np.stack([np.bincount(draw, minlength=len(ids)) for draw in draws])
    for arm in ARMS:
        for seed in SEEDS:
            name = f"{arm}-{seed}"
            arr = loaded[name]  # correct/swapped, bank, shots, type, tile, statistic
            values = metrics(arr.sum(axis=-2))
            pq = values["pq"]
            primary = arr[0, :, 1]
            # Identical bootstrap image multiplicities for every arm, seed, class and bank.
            sums = np.einsum("rt,bcte->rbce", multiplicity, primary, optimize=True)
            boot[name] = metrics(sums)["pq"].mean(axis=(1, 2))
            estimates[name] = pq[0, :, 1].mean()
            table[name] = dict(
                threshold=json.loads((base/"calibration"/(name+".json")).read_text())["threshold"],
                three_shot_macro={k: float(v[0, :, 1].mean()) for k, v in values.items()},
                three_shot_by_type={label: {k: float(v[0, :, 1, c].mean()) for k,v in values.items()}
                                    for c, label in enumerate(NAMES)},
                one_shot_pq=float(pq[0,:,0].mean()), swapped_three_shot_pq=float(pq[1,:,1].mean()),
                mixed_tile_three_shot_pq=metrics(np.compress(mixed, arr[:, :, 1], axis=-2).sum(axis=-2))["pq"].mean(axis=(1,2)).tolist()
                    if mixed.any() else [],
                three_minus_one_pq_by_bank=(pq[0,:,1]-pq[0,:,0]).mean(axis=-1).tolist())
    contrasts = {}
    for control in ("conv", "head"):
        differences = [estimates[f"hyperace-{s}"]-estimates[f"{control}-{s}"] for s in SEEDS]
        samples = np.mean([boot[f"hyperace-{s}"]-boot[f"{control}-{s}"] for s in SEEDS], axis=0)
        interval = np.quantile(samples, [0.025, 0.975]).tolist()
        contrasts["hyperace_minus_"+control] = dict(per_seed=differences, mean=np.mean(differences),
                                                    ci95=interval, passes=min(differences)>0 and interval[0]>0)
    for v in contrasts.values():
        v["passes"] = bool(v["passes"])
    write_json(base / "results.json", dict(tiles=len(ids), both_types_tiles=int(mixed.sum()),
               gt_by_type=dict(zip(NAMES, np.sum([r["counts"] for r in rows.values()], axis=0).tolist())),
               estimates=table, paired_contrasts=contrasts, supported=all(v["passes"] for v in contrasts.values())))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--from-predictions", action="store_true")
    p.add_argument("--lower-lr", action="store_true")
    args = p.parse_args()
    base = EVIDENCE / "lower-lr" if args.lower_lr else EVIDENCE
    if args.from_predictions:
        tiles = json.loads((EVIDENCE / "split.json").read_text())["tiles"]
        val_rows = [r for r in tiles if r["fold"] == 2]
        val_ids = [r["id"] for r in val_rows]
        for row in val_rows:
            assert file_hash(DATA / (row["id"]+".json")) == row["labels_sha256"]
        for arm in ARMS:
            for seed in SEEDS:
                name = f"{arm}-{seed}"
                path = base / "validation" / (name+".jsonl.gz")
                saved = json.loads((base / "calibration" / (name+".json")).read_text())
                assert saved["validation_sha256"] == file_hash(path)
                assert all(saved[k] == v for k, v in calibrate(path, val_ids).items())
        score_fold(base)
    report(base)
