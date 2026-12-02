"""Prepare and run the frozen-checkpoint, mixed-tile reference-switch experiment."""
import argparse
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image

from prepare import DATA, EVIDENCE, FOLDS, REV, ROOT, TYPES, file_hash, materialize, rank, source, write_json

OUT = EVIDENCE / "switch"
ARMS = ("hyperace", "head")
SEEDS = (17, 31)
BANK_SETS = ("unseen", "familiar")
PILOT_HASH = "f7c5ad18f2c52fb6e8652ea6994f8834f8f9706ec2bf08d457563be643782d31"


def mixed_tiles(fold, previous):
    import pyarrow.parquet as pq

    total, _, size, digest = FOLDS[fold - 1]
    path = source(fold, size, digest)
    excluded = {row["row"] for row in previous if row["fold"] == fold}
    categories = pq.read_table(path, columns=["categories"]).column(0).to_pylist()
    mixed = [i for i, labels in enumerate(categories) if all(c in labels for c in TYPES)]
    eligible = [i for i in mixed if i not in excluded]
    rows = materialize(fold, path, total, eligible)
    return rows, {"fold_rows": total, "mixed": len(mixed), "pilot_mixed": len(mixed)-len(rows)}


def disjoint(a, b):
    x, y, w, h = a
    u, v, s, t = b
    return x+w <= u or u+s <= x or y+h <= v or v+t <= y


def paired_boxes(row):
    key = row["id"]
    labels = json.loads((DATA / f"{key}.json").read_text())
    ordered = []
    for c in TYPES:
        candidates = []
        for j, obj in enumerate(labels):
            x, y, w, h = obj["box"]
            if obj["type"] == c and min(w, h) >= 6 and min(x, y) > 0 and max(x+w, y+h) < 256:
                candidates.append((rank(f"switch-v1/box/{row['row']}/{c}/{j}"), j))
        ordered.append([dict(id=key, type=c, instance=j, box=labels[j]["box"]) for _, j in sorted(candidates)])
    for a in ordered[0]:
        for b in ordered[1]:
            if disjoint(a["box"], b["box"]):
                return a, b
    return None


def prepare():
    pilot_path = EVIDENCE / "split.json"
    assert file_hash(pilot_path) == PILOT_HASH
    pilot = json.loads(pilot_path.read_text())
    used = {r["rgb_sha256"] for r in pilot["tiles"]}
    pool, support_flow = mixed_tiles(1, pilot["tiles"])
    supports, pairs = [], []
    for row in sorted(pool, key=lambda r: rank(f"switch-v1/tile/{r['row']}")):
        if row["rgb_sha256"] in used:
            continue
        pair = paired_boxes(row)
        if pair:
            supports.append(row)
            pairs.append(pair)
            used.add(row["rgb_sha256"])
        if len(pairs) == 9:
            break
    if len(pairs) != 9:
        raise ValueError("Insufficient eligible paired supports")
    banks = [[list(group) for group in zip(*pairs[i:i+3])] for i in range(0, 9, 3)]
    candidates, query_flow = mixed_tiles(3, pilot["tiles"])
    queries = []
    for row in candidates:
        if row["rgb_sha256"] not in used:
            used.add(row["rgb_sha256"])
            queries.append(row)
    query_flow.update(rgb_duplicates=len(candidates)-len(queries), retained=len(queries))
    assert queries and all(min(r["counts"]) > 0 for r in queries)
    OUT.mkdir(parents=True, exist_ok=True)
    # Compact two-type annotations for CPU-only replay, with persistent instance order.
    path = OUT / "truth.jsonl.gz"
    with path.with_suffix(".partial").open("wb") as raw, gzip.GzipFile(filename="", fileobj=raw, mode="wb", mtime=0) as stream:
        for row in queries:
            labels = json.loads((DATA / (row["id"]+".json")).read_text())
            items = [[obj["type"], obj["rle"]] for obj in labels]
            stream.write((json.dumps([row["id"], items], separators=(",", ":"))+"\n").encode())
    path.with_suffix(".partial").replace(path)
    manifest = dict(revision=REV, pilot_sha256=PILOT_HASH, truth_sha256=file_hash(path),
                    support_flow=support_flow, query_flow=query_flow, supports=supports, queries=queries, banks=banks)
    write_json(OUT / "split.json", manifest)
    print(query_flow, "new support tiles", len(supports))


def verify_supports(banks, rows):
    by_id = {row["id"]: row for row in rows}
    checked = set()
    for bank in banks:
        for category, refs in zip(TYPES, bank, strict=True):
            for ref in refs:
                key = ref["id"]
                path = DATA / (key+".json")
                if key not in checked:
                    rgb = np.asarray(Image.open(DATA / (key+".png")).convert("RGB"))
                    assert hashlib.sha256(rgb.tobytes()).hexdigest() == by_id[key]["rgb_sha256"]
                    assert file_hash(path) == by_id[key]["labels_sha256"]
                    checked.add(key)
                obj = json.loads(path.read_text())[ref["instance"]]
                assert category == obj["type"] == ref["type"] and obj["box"] == ref["box"]


def infer():
    import torch
    from experiment import Cohort, predict
    from model import adapter, open_model

    torch.set_num_threads(2)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    split_path = OUT / "split.json"
    split = json.loads(split_path.read_text())
    pilot_path = EVIDENCE / "split.json"
    assert file_hash(pilot_path) == split["pilot_sha256"] == PILOT_HASH
    pilot = json.loads(pilot_path.read_text())
    verify_supports(split["banks"], split["supports"])
    verify_supports(pilot["banks"], pilot["tiles"])
    base = open_model()
    cohort = Cohort(base, dict(tiles=split["queries"], banks=split["banks"]), [3])
    vectors = {"unseen": cohort.prompts, "familiar": Cohort.encode(base, pilot)}
    runs = {}
    for arm in ARMS:
        for seed in SEEDS:
            name = f"{arm}-{seed}"
            checkpoint = ROOT / "runs/lower-lr" / (name+".pt")
            cal_path = EVIDENCE / "lower-lr/calibration" / (name+".json")
            cal = json.loads(cal_path.read_text())
            assert cal["split_sha256"] == PILOT_HASH and file_hash(checkpoint) == cal["checkpoint_sha256"]
            model = open_model()
            fusion = adapter(arm, model)
            state = torch.load(checkpoint, map_location="cuda", weights_only=True)
            model.model[-1].load_state_dict(state["head"])
            fusion.load_state_dict(state["fusion"])
            record = dict(checkpoint_sha256=cal["checkpoint_sha256"], calibration_sha256=file_hash(cal_path),
                          threshold=cal["threshold"], streams={})
            for condition in BANK_SETS:
                path = OUT / condition / (name+".jsonl.gz")
                cohort.prompts = vectors[condition]
                predict(model, fusion, cohort, cohort.ids[3], cal["threshold"], path)
                record["streams"][condition] = file_hash(path)
            runs[name] = record
    write_json(OUT / "inference.json", dict(split_sha256=file_hash(split_path), runs=runs))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("prepare", "infer"))
    if parser.parse_args().stage == "prepare":
        prepare()
    else:
        infer()
