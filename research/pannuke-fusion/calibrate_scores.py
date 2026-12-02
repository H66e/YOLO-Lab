"""Fit bank-transfer calibrators; freeze choices before evaluating new fold-2 images."""
import argparse
import gzip
import json

import numpy as np
import torch
from scipy.optimize import minimize
from scipy.special import logsumexp, softmax, expit
from scipy.stats import rankdata
from torchvision.ops import nms

from calibration_study import OUT, SEEDS, arrays, inputs, overlap
from prepare import ROOT, file_hash, write_json
from score import matched_indices

METHODS = ("raw", "rank", "rank-hard")
THRESHOLDS = (.1, .2, .35, .5, .65)


def features(logits, method):
    logits = np.asarray(logits, dtype=np.float64)
    if method == "raw":
        return logits
    assert method in ("rank", "rank-hard") and len(logits) > 1
    ranks = (rankdata(logits, axis=0, method="average") - 1) / (len(logits) - 1)
    return np.column_stack((logits, ranks))


def optimize(x, y):
    mean, scale = x.mean(0), x.std(0)
    scale[scale < 1e-12] = 1.
    z = np.column_stack(((x - mean) / scale, np.ones(len(x))))
    counts = np.bincount(y, minlength=3)
    assert counts.min() > 0
    weights = 1 / (3 * counts[y])
    def objective(flat):
        coef = flat.reshape(z.shape[1], 3)
        scores = z @ coef
        loss = np.dot(weights, logsumexp(scores, axis=1) - scores[np.arange(len(y)), y])
        residual = softmax(scores, axis=1)
        residual[np.arange(len(y)), y] -= 1
        grad = z.T @ (weights[:, None] * residual)
        grad[:-1] += .001 * coef[:-1]
        return loss + .0005 * np.square(coef[:-1]).sum(), grad.ravel()
    result = minimize(objective, np.zeros(z.shape[1]*3), jac=True, method="L-BFGS-B",
                      options=dict(maxiter=300, gtol=1e-7, ftol=1e-12))
    assert result.success and np.isfinite(result.fun), result.message
    return dict(mean=mean.tolist(), scale=scale.tolist(), coefficients=result.x.reshape(-1, 3).tolist(),
                fit_counts=counts.tolist(), converged=bool(result.success), iterations=int(result.nit),
                objective=float(result.fun), gradient_max=float(np.abs(result.jac).max()))


def predict(logits, fitted):
    x = features(logits, fitted["method"])
    x = (x - np.array(fitted["mean"])) / np.array(fitted["scale"])
    return softmax(np.column_stack((x, np.ones(len(x)))) @ np.array(fitted["coefficients"]), axis=1)


def suppress(boxes, scores, threshold, cap):
    accepted = np.flatnonzero(scores > threshold)
    if not len(accepted):
        return accepted
    # CPU NMS fixes tie handling across GPU models and replay.
    keep = nms(torch.from_numpy(boxes[accepted].astype(np.float32)),
               torch.from_numpy(scores[accepted].astype(np.float32)), .2).numpy()[:cap]
    return accepted[keep]


def select(boxes, logits, fitted=None, threshold=None):
    if fitted is None:
        return [suppress(boxes, expit(logits[:, c]), t, 150) for c, t in enumerate((.02, .002))]
    probability = predict(logits, fitted)[:, 1:]
    category = probability.argmax(1)
    keep = suppress(boxes, probability.max(1), threshold, 300)
    return [keep[category[keep] == c][:150] for c in (0, 1)]


def counts(selected, iou, labels):
    output = []
    for c, keep in enumerate(selected):
        _, gt = matched_indices(iou[keep])
        tp = int((labels[gt] == c).sum())
        output.append([tp, len(keep) - tp, int((labels == c).sum()) - tp])
    return np.array(output)


def metrics(sums):
    tp, fp, fn = np.moveaxis(sums, -1, 0)
    def divide(a, b):
        return np.divide(a, b, out=np.zeros_like(a, dtype=float), where=b > 0)
    return np.stack((divide(tp, tp+fp), divide(tp, tp+fn), divide(2*tp, 2*tp+fp+fn)), axis=-1)


def key(method, seed, bank):
    return f"{method}-{seed}-bank{bank+1}"


def background_samples(background, logits, method, rng):
    if method != "rank-hard":
        return rng.choice(background, min(256, len(background)), replace=False)
    order = np.argsort(-logits[background].max(1), kind="stable")
    hard, remaining = background[order[:128]], background[order[128:]]
    random = rng.choice(remaining, min(128, len(remaining)), replace=False)
    return np.concatenate((hard, random))


def fit():
    split, ground = inputs()
    fit_ids = {r["id"] for r in split["parts"]["fit"]}
    models = {}
    for seed in SEEDS:
        data = arrays("development", seed)
        ious = [overlap(data, i, ground[tile][1]) for i, tile in enumerate(data["ids"])]
        for bank in range(3):
            fitting_banks = [b for b in range(3) if b != bank]
            for method in METHODS:
                xs, ys = [], []
                rng = np.random.default_rng(20261206)
                for i, tile in enumerate(data["ids"]):
                    if tile not in fit_ids:
                        continue
                    best, maximum = ious[i].argmax(1), ious[i].max(1)
                    positives, background = np.flatnonzero(maximum > .5), np.flatnonzero(maximum <= .1)
                    for b in fitting_banks:
                        negatives = background_samples(background, data["logits"][i, :, b], method, rng)
                        keep = np.concatenate((positives, negatives))
                        xs.append(features(data["logits"][i, :, b], method)[keep])
                        ys.append(np.concatenate((ground[tile][0][best[positives]] + 1, np.zeros(len(negatives), int))))
                fitted = optimize(np.concatenate(xs), np.concatenate(ys)) | dict(method=method, seed=seed,
                         held_out_bank=bank, fitting_banks=fitting_banks, fit_images=len(fit_ids))
                base, trials = [], [[] for _ in THRESHOLDS]
                for b in fitting_banks:
                    baseline, options = [], [[] for _ in THRESHOLDS]
                    for i, tile in enumerate(data["ids"]):
                        if tile in fit_ids:
                            continue
                        boxes, logits, labels = data["boxes"][i], data["logits"][i, :, b], ground[tile][0]
                        baseline.append(counts(select(boxes, logits), ious[i], labels))
                        for j, t in enumerate(THRESHOLDS):
                            options[j].append(counts(select(boxes, logits, fitted, t), ious[i], labels))
                    base.append(metrics(np.sum(baseline, axis=0)))
                    for j in range(len(THRESHOLDS)):
                        trials[j].append(metrics(np.sum(options[j], axis=0)))
                base, trials = np.mean(base, axis=0), np.mean(trials, axis=1)
                gains = trials[:, :, 1:] - base[:, 1:]
                best = max(range(len(THRESHOLDS)), key=lambda j: (gains[j].min(), trials[j, :, 2].mean(), THRESHOLDS[j]))
                fitted.update(threshold=THRESHOLDS[best], selection_grid=list(THRESHOLDS),
                              calibration_baseline=base.tolist(), calibration_metrics=trials.tolist(),
                              calibration_min_gains=gains.min(axis=(1, 2)).tolist())
                models[key(method, seed, bank)] = fitted
                print(key(method, seed, bank), "threshold", fitted["threshold"], "min gain", gains[best].min(), flush=True)
    write_json(OUT / "fits.json", dict(split_sha256=file_hash(OUT / "split.json"),
               development_sha256=file_hash(OUT / "development.json"), models=models,
               code_sha256=file_hash(ROOT / "calibrate_scores.py"),
               development_addendum_sha256=file_hash(ROOT / "calibration/DEVELOPMENT.md")))


def evaluate():
    split, ground = inputs()
    fits = json.loads((OUT / "fits.json").read_text())
    manifest = json.loads((OUT / "test.json").read_text())
    assert manifest["frozen_fits_sha256"] == file_hash(OUT / "fits.json")
    assert fits["split_sha256"] == file_hash(OUT / "split.json")
    assert fits["code_sha256"] == file_hash(ROOT / "calibrate_scores.py")
    assert fits["development_addendum_sha256"] == file_hash(ROOT / "calibration/DEVELOPMENT.md")
    ids = [r["id"] for r in split["parts"]["test"]]
    scores = {m: [] for m in ("baseline", *METHODS)}
    groups, coverage = [], []
    with (OUT / "predictions.jsonl.gz").open("wb") as raw, gzip.GzipFile(filename="", fileobj=raw, mode="wb", mtime=0) as stream:
        for seed in SEEDS:
            data = arrays("test", seed)
            assert data["ids"].tolist() == ids
            ious = [overlap(data, i, ground[tile][1]) for i, tile in enumerate(ids)]
            covered = np.zeros(2, int)
            for tile, iou in zip(ids, ious):
                for c in (0, 1):
                    covered[c] += ((iou.max(0) > .5) & (ground[tile][0] == c)).sum()
            coverage.append(covered.tolist())
            for bank in range(3):
                group = dict(seed=seed, bank=bank+1, methods={})
                for method in scores:
                    fitted = None if method == "baseline" else fits["models"][key(method, seed, bank)]
                    tensor = []
                    for i, tile in enumerate(ids):
                        selected = select(data["boxes"][i], data["logits"][i, :, bank], fitted,
                                          fitted["threshold"] if fitted else None)
                        tensor.append(counts(selected, ious[i], ground[tile][0]))
                        stream.write((json.dumps([method, seed, bank, tile, [x.tolist() for x in selected]],
                                                 separators=(",", ":")) + "\n").encode())
                    scores[method].append(tensor)
                    summed = np.sum(tensor, axis=0)
                    group["methods"][method] = dict(metrics=metrics(summed).tolist(), counts=summed.tolist(),
                                                    threshold=fitted["threshold"] if fitted else None)
                groups.append(group)
    scores = {m: np.array(a) for m, a in scores.items()}  # group, image, type, tp/fp/fn
    np.savez_compressed(OUT / "tile_scores.npz", ids=np.array(ids), **scores)
    rng = np.random.default_rng(20261207)
    draws = rng.integers(len(ids), size=(5000, len(ids)))
    weights = np.stack([np.bincount(d, minlength=len(ids)) for d in draws])
    means, boot, tables = {}, {}, {}
    for method, tensor in scores.items():
        per_group = metrics(tensor.sum(axis=1))
        means[method] = per_group.mean(0)
        boot[method] = metrics(np.einsum("rt,gtcs->rgcs", weights, tensor)).mean(1)
        base = metrics(scores["baseline"].sum(axis=1))
        tables[method] = dict(metrics=means[method].tolist(),
                             all_four_improved_groups=int(((per_group[:, :, 1:] - base[:, :, 1:]) > 0).all(axis=(1, 2)).sum()))
    contrasts = {}
    for method in METHODS:
        contrasts[method + "_minus_baseline"] = dict(
            delta=(means[method][:, 1:] - means["baseline"][:, 1:]).tolist(),
            ci9875=np.quantile(boot[method][:, :, 1:] - boot["baseline"][:, :, 1:], [.00625, .99375], axis=0).tolist())
    contrasts["rank_minus_raw_macro_f1"] = dict(delta=float((means["rank"][:, 2] - means["raw"][:, 2]).mean()),
        ci95=np.quantile((boot["rank"][:, :, 2] - boot["raw"][:, :, 2]).mean(1), [.025, .975]).tolist())
    contrasts["rank_hard_minus_rank_macro_f1"] = dict(delta=float((means["rank-hard"][:, 2] - means["rank"][:, 2]).mean()),
        ci95=np.quantile((boot["rank-hard"][:, :, 2] - boot["rank"][:, :, 2]).mean(1), [.025, .975]).tolist())
    totals = np.sum([r["counts"] for r in split["parts"]["test"]], axis=0)
    write_json(OUT / "results.json", dict(images=len(ids), gt_by_type=totals.tolist(), types=["inflammatory", "epithelial"],
        metric_order=["precision", "recall", "f1"], count_order=["tp", "fp", "fn"],
        methods=tables, groups=groups, contrasts=contrasts, geometry_coverage=(np.array(coverage)/totals).tolist(),
        hashes={name: file_hash(OUT / name) for name in ("split.json", "fits.json", "test.json", "tile_scores.npz", "predictions.jsonl.gz")}))
    print(json.dumps(tables, indent=2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("fit", "evaluate"))
    args = parser.parse_args()
    torch.set_num_threads(1)
    fit() if args.stage == "fit" else evaluate()
