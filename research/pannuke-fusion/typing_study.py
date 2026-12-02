"""Isolate a single type-decision offset on unchanged baseline proposals and masks."""
import argparse
import gzip
import json

import numpy as np
import torch
from scipy.special import expit

from calibrate_scores import counts as detection_counts, metrics as detection_metrics
from calibration_study import OUT as SOURCE, SEEDS, arrays, inputs, overlap
from candidate_engine import retained_candidates
from prepare import EVIDENCE, ROOT, file_hash, write_json
from score import matched_indices

OUT = EVIDENCE / "typing"
PARTS = ("fit", "development", "audit")
METHODS = ("zero", "offset")
GROUPS = [(s, b) for s in SEEDS for b in range(3)]


def dump_rows(path, rows):
    path.parent.mkdir(exist_ok=True, parents=True)
    with path.open("wb") as raw, gzip.GzipFile(filename="", fileobj=raw, mode="wb", mtime=0) as stream:
        for row in rows:
            stream.write((json.dumps(row, separators=(",", ":"), allow_nan=False) + "\n").encode())


def read_rows(path):
    with gzip.open(path, "rt") as stream:
        return list(map(json.loads, stream))


def proposal_union(streams):
    """Identity bookkeeping only: preserve both original lists without another NMS."""
    anchors = np.unique(np.concatenate(streams)).astype(int)
    flags = np.isin(anchors, streams[0]).astype(int) + 2*np.isin(anchors, streams[1])
    return anchors, flags


def assign(margins, offset):
    # Equal margins belong to epithelial, identically in fit and evaluation.
    return (np.asarray(margins, dtype=np.float64) <= offset).astype(np.int8)


def confusion(labels, predicted):
    return np.bincount(2*np.asarray(labels, int) + np.asarray(predicted, int), minlength=4).reshape(2, 2)


def recalls(matrix):
    denominators = np.sum(matrix, axis=-1)
    assert np.all(denominators > 0), "Conditional type metric requires both target classes"
    return np.diagonal(matrix, axis1=-2, axis2=-1) / denominators


def fit_offset(banks):
    margins, labels, weights = [], [], []
    for d, y in banks:
        d, y = np.asarray(d, np.float64), np.asarray(y, int)
        sizes = np.bincount(y, minlength=2)
        assert sizes.min() > 0 and np.isfinite(d).all()
        margins.append(d)
        labels.append(y)
        weights.append(1 / (len(banks) * 2 * sizes[y]))
    d, y, w = np.concatenate(margins), np.concatenate(labels), np.concatenate(weights)
    unique = np.unique(d)
    candidates = np.unique(np.r_[0., np.nextafter(unique[0], -np.inf),
                                 unique[:-1] + np.diff(unique)/2, unique[-1]])
    order = np.argsort(d, kind="stable")
    change = np.where(y[order] == 1, w[order], -w[order])
    cumulative = np.r_[0., np.cumsum(change)]
    accuracy = w[y == 0].sum() + cumulative[np.searchsorted(d[order], candidates, side="right")]
    eligible = np.flatnonzero(accuracy >= accuracy.max() - 1e-12)
    best = min(eligible, key=lambda i: (abs(candidates[i]), candidates[i]))
    delta = float(candidates[best])
    # Independently recompute the objective at the selected offset.
    exact = np.mean([recalls(confusion(b[1], assign(b[0], delta))).mean() for b in banks])
    np.testing.assert_allclose(exact, accuracy[best], atol=1e-12, rtol=0)
    return dict(delta=delta, candidate_offsets=len(candidates), balanced_accuracy=float(exact),
                zero_balanced_accuracy=float(np.mean([recalls(confusion(b[1], assign(b[0], 0))).mean() for b in banks])),
                class_counts_by_bank=[np.bincount(b[1], minlength=2).tolist() for b in banks])


def source_records():
    split, ground = inputs()
    partition = {r["id"]: part for key, part in (("fit", "fit"), ("calibration", "development"), ("test", "audit"))
                 for r in split["parts"][key]}
    previous = {(seed, bank, tile): chosen for method, seed, bank, tile, chosen in
                read_rows(SOURCE / "predictions.jsonl.gz") if method == "baseline"}
    with np.load(SOURCE / "tile_scores.npz") as z:
        original = z["baseline"]
        original_pos = {key: i for i, key in enumerate(z["ids"])}
    for seed in SEEDS:
        for source_part in ("development", "test"):
            data = arrays(source_part, seed)
            for i, tile in enumerate(data["ids"]):
                labels, annotations = ground[tile]
                iou = overlap(data, i, annotations)
                for bank in range(3):
                    logits = data["logits"][i, :, bank]
                    streams = [retained_candidates(data["boxes"][i], expit(logits[:, c]), cutoff, .2, 150)[1]
                               for c, cutoff in enumerate((.02, .002))]
                    counts = detection_counts(streams, iou, labels)
                    if source_part == "test":
                        assert [a.tolist() for a in streams] == previous[seed, bank, str(tile)]
                        np.testing.assert_array_equal(counts, original[GROUPS.index((seed, bank)), original_pos[tile]])
                    anchors, flags = proposal_union(streams)
                    positions, gt = matched_indices(iou[anchors])
                    # Assignment is computed once without using a predicted type.
                    margin = logits[anchors, 0].astype(np.float64) - logits[anchors, 1].astype(np.float64)
                    yield partition[tile], dict(seed=seed, bank=bank, tile=str(tile),
                        streams=[a.tolist() for a in streams], anchors=anchors.tolist(), membership=flags.tolist(),
                        margin=margin.tolist(), matched_positions=positions.tolist(), matched_gt=gt.tolist(),
                        matched_types=labels[gt].tolist(), matched_iou=iou[anchors[positions], gt].tolist(),
                        gt_counts=np.bincount(labels, minlength=2).tolist(), baseline_counts=counts.tolist())


def freeze():
    records = {part: [] for part in PARTS}
    for part, row in source_records():
        records[part].append(row)
    for part, rows in records.items():
        dump_rows(OUT / (part + ".jsonl.gz"), rows)
    source_names = ("split.json", "truth.jsonl.gz", "development.json", "test.json", "predictions.jsonl.gz",
                    "tile_scores.npz", "development-17.npz", "development-31.npz", "test-17.npz", "test-31.npz")
    write_json(OUT / "proposals.json", dict(
        protocol_sha256=file_hash(ROOT / "typing/PROTOCOL.md"), code_sha256=file_hash(ROOT / "typing_study.py"),
        sources={name: file_hash(SOURCE / name) for name in source_names},
        files={part: dict(sha256=file_hash(OUT / (part + ".jsonl.gz")), records=len(records[part])) for part in PARTS},
        groups=[dict(seed=s, bank=b+1) for s, b in GROUPS],
        baseline=dict(confidence=[.02, .002], nms_iou=.2, max_det_per_prompt=150, mask_iou=.5),
        reused_images=True, original_audit_records_checked=len(records["audit"])))
    print("Frozen proposal records", {p: len(r) for p, r in records.items()}, flush=True)


def load(part):
    manifest = json.loads((OUT / "proposals.json").read_text())
    assert manifest["protocol_sha256"] == file_hash(ROOT / "typing/PROTOCOL.md")
    assert manifest["code_sha256"] == file_hash(ROOT / "typing_study.py")
    path = OUT / (part + ".jsonl.gz")
    assert file_hash(path) == manifest["files"][part]["sha256"]
    rows = read_rows(path)
    assert len(rows) == manifest["files"][part]["records"]
    return rows


def fitted_records(rows):
    fits = []
    for seed, bank in GROUPS:
        others = [b for b in range(3) if b != bank]
        banks = []
        for b in others:
            records = [r for r in rows if r["seed"] == seed and r["bank"] == b]
            assert len(records) == 64
            d = np.concatenate([np.array(r["margin"])[r["matched_positions"]] for r in records])
            y = np.concatenate([r["matched_types"] for r in records]).astype(int)
            banks.append((d, y))
        fits.append(fit_offset(banks) | dict(seed=seed, held_out_bank=bank, fitting_banks=others))
    return fits


def fit():
    fits = fitted_records(load("fit"))
    write_json(OUT / "offsets.json", dict(proposals_sha256=file_hash(OUT / "proposals.json"), fits=fits))
    for item in fits:
        print(item["seed"], item["held_out_bank"]+1, "delta", round(item["delta"], 6),
              "fit BA", round(item["balanced_accuracy"], 6), flush=True)


def score_part(part, fits):
    records = load(part)
    ids = [r["tile"] for r in records if (r["seed"], r["bank"]) == GROUPS[0]]
    assert len(ids) == len(set(ids))
    pos = {key: i for i, key in enumerate(ids)}
    matrices = {m: np.zeros((6, len(ids), 2, 2), np.int64) for m in METHODS}
    native = np.zeros((6, len(ids), 2, 3), np.int64)
    geometry = np.zeros((6, len(ids), 5), np.int64)
    baseline = np.zeros((6, len(ids), 2, 3), np.int64)
    truth = np.zeros((6, len(ids), 2), np.int64)
    predictions, seen = [], set()
    for row in records:
        g, i = GROUPS.index((row["seed"], row["bank"])), pos[row["tile"]]
        assert (g, i) not in seen
        seen.add((g, i))
        d, y = np.array(row["margin"]), np.array(row["matched_types"], int)
        picked = np.array(row["matched_positions"], int)
        output = {}
        for method in METHODS:
            pred = assign(d, 0 if method == "zero" else fits[g]["delta"])
            assert len(pred) == len(row["anchors"])
            matrices[method][g, i] = confusion(y, pred[picked])
            output[method] = pred.tolist()
        membership = np.array(row["membership"], int)
        native[g, i] = np.bincount(3*y + membership[picked] - 1, minlength=6).reshape(2, 3)
        geometry[g, i] = [len(s) for s in row["streams"]] + [len(d), len(picked), int((membership == 3).sum())]
        baseline[g, i] = row["baseline_counts"]
        truth[g, i] = row["gt_counts"]
        predictions.append(dict(seed=row["seed"], bank=row["bank"], tile=row["tile"], labels=output))
    assert len(seen) == 6*len(ids)
    np.testing.assert_array_equal(matrices["zero"].sum(-1), matrices["offset"].sum(-1))
    return dict(ids=np.array(ids), native=native, geometry=geometry, baseline=baseline, truth=truth, **matrices), predictions


def summary(tensor, bootstrap):
    per_group = {m: recalls(tensor[m].sum(axis=1)) for m in METHODS}
    means = {m: x.mean(0) for m, x in per_group.items()}
    change = per_group["offset"] - per_group["zero"]
    rows = []
    for g, (seed, bank) in enumerate(GROUPS):
        matched = tensor["zero"][g].sum(axis=(0, 2))
        gt = tensor["truth"][g].sum(0)
        rows.append(dict(seed=seed, bank=bank+1, matched_gt=matched.tolist(), total_gt=gt.tolist(),
                         fixed_instance_recall=(matched / gt).tolist(),
                         geometry_counts=tensor["geometry"][g].sum(0).tolist(),
                         native_membership=tensor["native"][g].sum(0).tolist(),
                         baseline_detection_metrics=detection_metrics(tensor["baseline"][g].sum(0)).tolist(),
                         methods={m: dict(type_recall=per_group[m][g].tolist(),
                             balanced_accuracy=float(per_group[m][g].mean()),
                             confusion=tensor[m][g].sum(0).tolist()) for m in METHODS}))
    result = dict(images=len(tensor["ids"]), groups=rows,
                  methods={m: dict(type_recall=means[m].tolist(), balanced_accuracy=float(means[m].mean())) for m in METHODS},
                  delta_type_recall=change.mean(0).tolist(), delta_balanced_accuracy=float(change.mean()),
                  groups_improving_balanced_accuracy=int((change.mean(1) > 0).sum()),
                  fixed_instance_recall=np.mean([r["fixed_instance_recall"] for r in rows], axis=0).tolist())
    if bootstrap:
        rng = np.random.default_rng(20261208)
        draws = rng.integers(len(tensor["ids"]), size=(5000, len(tensor["ids"])))
        weights = np.stack([np.bincount(d, minlength=len(tensor["ids"])) for d in draws])
        boot = {m: recalls(np.einsum("rt,gtij->rgij", weights, tensor[m])).mean(1) for m in METHODS}
        diff = boot["offset"] - boot["zero"]
        result.update(delta_balanced_accuracy_ci95=np.quantile(diff.mean(1), [.025, .975]).tolist(),
                      delta_type_recall_ci975=np.quantile(diff, [.0125, .9875], axis=0).tolist())
        result["passes"] = bool(result["delta_balanced_accuracy_ci95"][0] > 0 and
                                (change.mean(0) >= 0).all() and (change.mean(1) > 0).all())
    return result


def evaluate():
    fitted = json.loads((OUT / "offsets.json").read_text())
    assert fitted["proposals_sha256"] == file_hash(OUT / "proposals.json")
    reports = {}
    for part in ("development", "audit"):
        tensor, predictions = score_part(part, fitted["fits"])
        np.savez_compressed(OUT / (part + "-scores.npz"), **tensor)
        dump_rows(OUT / (part + "-labels.jsonl.gz"), predictions)
        reports[part] = summary(tensor, bootstrap=(part == "audit"))
    write_json(OUT / "results.json", dict(reused_images=True, metric="type classification conditional on fixed geometric matches",
        type_order=["inflammatory", "epithelial"], native_order=["inflammatory_only", "epithelial_only", "both"],
        geometry_order=["inflammatory_stream", "epithelial_stream", "unique_anchors", "matched_targets", "shared_anchors"],
        baseline_metric_order=["precision", "recall", "f1"], parts=reports,
        hashes={name: file_hash(OUT / name) for name in ("proposals.json", "offsets.json", "development-scores.npz",
                         "audit-scores.npz", "development-labels.jsonl.gz", "audit-labels.jsonl.gz")}))
    print(json.dumps(reports["audit"]["methods"], indent=2), "passes", reports["audit"]["passes"], flush=True)


def verify():
    manifest = json.loads((OUT / "proposals.json").read_text())
    for name, digest in manifest["sources"].items():
        assert file_hash(SOURCE / name) == digest
    saved = {p: {(r["seed"], r["bank"], r["tile"]): r for r in load(p)} for p in PARTS}
    checked = 0
    for part, row in source_records():
        assert saved[part].pop((row["seed"], row["bank"], row["tile"])) == row
        checked += 1
    assert not any(saved.values())
    fitted = json.loads((OUT / "offsets.json").read_text())
    assert fitted["proposals_sha256"] == file_hash(OUT / "proposals.json")
    assert fitted["fits"] == fitted_records(load("fit"))
    result = json.loads((OUT / "results.json").read_text())
    for name, digest in result["hashes"].items():
        assert file_hash(OUT / name) == digest
    for part in ("development", "audit"):
        tensor, predictions = score_part(part, fitted["fits"])
        assert predictions == read_rows(OUT / (part + "-labels.jsonl.gz"))
        with np.load(OUT / (part + "-scores.npz")) as old:
            for name, array in tensor.items():
                np.testing.assert_array_equal(old[name], array)
        assert summary(tensor, bootstrap=(part == "audit")) == result["parts"][part]
    write_json(OUT / "verification.json", dict(results_sha256=file_hash(OUT / "results.json"),
        proposal_records_rebuilt=checked, audit_baseline_records_equal=manifest["original_audit_records_checked"],
        offsets_refitted=6, types_only=True, original_sources_unchanged=True))
    print(f"Rebuilt {checked} proposal/matching records; refitted six offsets; replayed all labels and metrics", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("freeze", "fit", "evaluate", "verify"))
    args = parser.parse_args()
    torch.set_num_threads(1)
    {"freeze": freeze, "fit": fit, "evaluate": evaluate, "verify": verify}[args.stage]()
