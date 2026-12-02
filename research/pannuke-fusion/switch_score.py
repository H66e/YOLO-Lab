"""Replay which annotated nuclei were selected by each reference type."""
import argparse
import gzip
import json

import numpy as np
from pycocotools import mask as coco

from prepare import NAMES, TYPES, file_hash, write_json
from score import matched_indices, rle
from switch_study import ARMS, BANK_SETS, OUT, SEEDS

FIELDS = ("own_only", "opposite_only", "both", "neither", "own_iou", "opposite_iou",
          "own_predictions", "opposite_predictions")


def load_inputs():
    split_path = OUT / "split.json"
    split = json.loads(split_path.read_text())
    provenance = json.loads((OUT / "inference.json").read_text())
    path = OUT / "truth.jsonl.gz"
    assert file_hash(split_path) == provenance["split_sha256"] and file_hash(path) == split["truth_sha256"]
    ground = {}
    with gzip.open(path, "rt") as f:
        for line in f:
            key, items = json.loads(line)
            assert key not in ground
            ground[key] = (np.array([TYPES.index(c) for c, _ in items]), [rle(s) for _, s in items])
    expected = {r["id"]: r["counts"] for r in split["queries"]}
    assert list(ground) == list(expected)
    for key, (labels, _) in ground.items():
        assert np.bincount(labels, minlength=2).tolist() == expected[key] and min(expected[key]) > 0
    return ground, provenance


def rows(path):
    with gzip.open(path, "rt") as f:
        for line in f:
            yield json.loads(line)


def matched_masks(predictions, annotations):
    ious = np.asarray(coco.iou(predictions, annotations, [0] * len(annotations))).reshape(len(predictions), len(annotations))
    pred_idx, gt_idx = matched_indices(ious)
    hits = np.zeros(len(annotations))
    hits[gt_idx] = ious[pred_idx, gt_idx]
    return hits


def paired_counts(labels, hits, n_preds):
    counts = np.zeros((2, len(FIELDS)))
    for c in range(2):
        own, opposite = hits[c, labels == c], hits[1-c, labels == c]
        a, b = own > 0, opposite > 0
        counts[c] = [(a & ~b).sum(), (b & ~a).sum(), (a & b).sum(), (~a & ~b).sum(),
                     own.sum(), opposite.sum(), n_preds[c], n_preds[1-c]]
    return counts


def score_stream(path, ground, threshold):
    # Keep only hit vectors until the opposite prompt arrives for the same tile.
    ids = {key: i for i, key in enumerate(ground)}
    result = np.full((3, 2, len(ids), 2, len(FIELDS)), np.nan)
    pending = {}
    for key, bank, shots, c, objects in rows(path):
        assert bank in range(3) and shots in (1, 3) and c in TYPES
        index = (bank, shots//2, ids[key])
        assert np.isnan(result[index]).all()
        labels, gt = ground[key]
        assert all(threshold <= score <= 1 for score, _ in objects)
        pred = [rle(mask) for _, mask in objects]
        pair = pending.setdefault(index, {})
        assert c not in pair
        pair[c] = matched_masks(pred, gt), len(pred)
        if len(pair) == 2:
            hits, sizes = zip(*(pair[t] for t in TYPES))
            result[index] = paired_counts(labels, np.stack(hits), sizes)
            del pending[index]
    assert not pending and np.isfinite(result).all()
    return result


def statistics(counts):
    own, opposite, both, neither, iou, wrong_iou, n_pred, n_wrong = np.moveaxis(counts, -1, 0)
    total = own + opposite + both + neither
    return dict(own_recall=(own+both)/total, opposite_recall=(opposite+both)/total,
                recall_gain=(own-opposite)/total, own_only=own/total, opposite_only=opposite/total,
                both=both/total, neither=neither/total, correct_pq=2*iou/(n_pred+total),
                swapped_pq=2*wrong_iou/(n_wrong+total))


def summarize(arr, multiplicity):
    # seed x bank x tile x type x field; each seed/bank sees identical annotations.
    cells = statistics(arr.sum(axis=2))
    values = {k: v.mean(axis=(0, 1)).tolist() for k, v in cells.items()}
    averaged = arr.mean(axis=(0, 1))
    draw_counts = (multiplicity @ averaged.reshape(len(averaged), -1)).reshape(-1, 2, len(FIELDS))
    intervals = np.quantile(statistics(draw_counts)["recall_gain"], [0.0125, 0.9875], axis=0).T
    by_seed = cells["recall_gain"].mean(axis=1)
    tile_gain = statistics(averaged)["recall_gain"]
    values.update(recall_gain_interval=intervals.tolist(), recall_gain_by_seed=by_seed.tolist(),
                  recall_gain_by_bank=cells["recall_gain"].mean(axis=0).tolist(),
                  recall_gain_by_seed_bank=cells["recall_gain"].tolist(),
                  tiles_improving_in_both=int((tile_gain > 0).all(axis=1).sum()),
                  tiles_improving_by_type=(tile_gain > 0).sum(axis=0).tolist(),
                  tiles_tied_by_type=(tile_gain == 0).sum(axis=0).tolist(),
                  bidirectional=bool((by_seed > 0).all() and (intervals[:, 0] > 0).all()))
    return values


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--from-counts", action="store_true", help="Start at the saved per-tile counts")
    args = parser.parse_args()
    ground, provenance = load_inputs()
    ids = list(ground)
    path = OUT / "tile_counts.npz"
    if not args.from_counts:
        arrays = {}
        for condition in BANK_SETS:
            for arm in ARMS:
                per_seed = []
                for seed in SEEDS:
                    name = f"{arm}-{seed}"
                    stream = OUT / condition / (name+".jsonl.gz")
                    record = provenance["runs"][name]
                    assert file_hash(stream) == record["streams"][condition]
                    per_seed.append(score_stream(stream, ground, record["threshold"]))
                arrays[f"{condition}_{arm}"] = np.stack(per_seed)
        np.savez_compressed(path, ids=np.array(ids), fields=np.array(FIELDS), **arrays)
    draws = np.random.default_rng(20261203).integers(0, len(ids), (5000, len(ids)))
    multiplicity = np.stack([np.bincount(row, minlength=len(ids)) for row in draws])
    results = {}
    with np.load(path) as cache:
        assert cache["ids"].tolist() == ids and cache["fields"].tolist() == list(FIELDS)
        for condition in BANK_SETS:
            for arm in ARMS:
                for i, shots in enumerate((1, 3)):
                    counts = cache[f"{condition}_{arm}"][:, :, i]
                    results[f"{condition}_{arm}_{shots}"] = summarize(counts, multiplicity)
    write_json(OUT / "results.json", dict(tiles=len(ids), classes=NAMES, seeds=SEEDS, banks=[0, 1, 2],
                                          bootstrap_tile_draws=5000, estimates=results))


if __name__ == "__main__":
    main()
