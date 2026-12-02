"""Post-hoc error decomposition and full replay of the archived selected anchor IDs."""
import gzip
import json

import numpy as np

from calibration_study import OUT, SEEDS, arrays, inputs, overlap
from calibrate_scores import counts
from prepare import EVIDENCE, ROOT, file_hash, write_json
from score import matched_indices


def main():
    split, ground = inputs()
    old = json.loads((EVIDENCE / "split.json").read_text())["tiles"]
    switch = json.loads((EVIDENCE / "switch/split.json").read_text())
    old += switch["supports"] + switch["queries"]
    selected = [r for rows in split["parts"].values() for r in rows]
    assert [len(split["parts"][k]) for k in ("fit", "calibration", "test")] == [64, 32, 128]
    for field in ("id", "rgb_sha256"):
        values = [r[field] for r in selected]
        assert len(set(values)) == len(values)
        assert not set(values) & {r[field] for r in old}
    fits = json.loads((OUT / "fits.json").read_text())
    assert len(fits["models"]) == 18
    assert fits["code_sha256"] == file_hash(ROOT / "calibrate_scores.py")
    assert fits["development_sha256"] == file_hash(OUT / "development.json")
    assert fits["development_addendum_sha256"] == file_hash(ROOT / "calibration/DEVELOPMENT.md")
    for model in fits["models"].values():
        assert model["held_out_bank"] not in model["fitting_banks"]
        assert len(model["fitting_banks"]) == 2 and model["converged"]
        trials, base = np.array(model["calibration_metrics"]), np.array(model["calibration_baseline"])
        gains = trials[:, :, 1:] - base[:, 1:]
        grid = model["selection_grid"]
        best = max(range(len(grid)), key=lambda j: (gains[j].min(), trials[j, :, 2].mean(), grid[j]))
        assert model["threshold"] == grid[best]
    report = json.loads((OUT / "results.json").read_text())
    for name, digest in report["hashes"].items():
        assert file_hash(OUT / name) == digest
    with gzip.open(OUT / "predictions.jsonl.gz", "rt") as stream:
        records = list(map(json.loads, stream))
    with np.load(OUT / "tile_scores.npz") as archive:
        ids = archive["ids"].tolist()
        expected = {m: archive[m] for m in report["methods"]}
    # Each bucket is disjoint; bad_geometry includes localization/mask failures,
    # detections of other PanNuke classes and background, which cannot be separated here.
    buckets = {m: np.zeros((6, 2, 4), dtype=int) for m in expected}
    seen = set()
    for si, seed in enumerate(SEEDS):
        data = arrays("test", seed)
        ious = {tile: overlap(data, i, ground[tile][1]) for i, tile in enumerate(ids)}
        for method, s, bank, tile, selected in records:
            if s != seed:
                continue
            identity = method, s, bank, tile
            assert identity not in seen
            seen.add(identity)
            g, i = si*3+bank, ids.index(tile)
            selected = [np.array(x, dtype=int) for x in selected]
            assert all(len(set(x)) == len(x) and len(x) <= 150 for x in selected)
            assert all(np.all((x >= 0) & (x < 3024)) for x in selected)
            if method != "baseline":
                assert not set(selected[0]) & set(selected[1])
            iou, labels = ious[tile], ground[tile][0]
            np.testing.assert_equal(counts(selected, iou, labels), expected[method][g, i])
            for c, keep in enumerate(selected):
                pred, gt = matched_indices(iou[keep])
                correct = int((labels[gt] == c).sum())
                unmatched = np.ones(len(keep), dtype=bool)
                unmatched[pred] = False
                good = iou[keep].max(1) > .5
                row = [correct, len(gt)-correct, int((unmatched & good).sum()), int((unmatched & ~good).sum())]
                assert sum(row) == len(keep)
                buckets[method][g, c] += row
    assert len(seen) == len(expected) * 6 * len(ids)
    total = np.sum([r["counts"] for r in split["parts"]["test"]], axis=0)
    write_json(OUT / "audit.json", dict(results_sha256=file_hash(OUT / "results.json"),
        replayed_records=len(seen), disjoint_new_images=len(selected), frozen_models_checked=18, types=report["types"],
        components=["correct_type", "wrong_target_type", "unmatched_with_good_geometry", "no_target_iou_above_0.5"],
        groups={m: a.tolist() for m, a in buckets.items()},
        mean_group_counts={m: a.mean(0).tolist() for m, a in buckets.items()},
        predictions_per_target={m: (a.sum(2)/total).mean(0).tolist() for m, a in buckets.items()}))
    print("Replayed", len(seen), "method/seed/bank/image records with identical counts")


if __name__ == "__main__":
    main()
