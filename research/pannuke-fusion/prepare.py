"""Verify the three pinned source files and materialize the prespecified tiles."""
import argparse
import hashlib
import io
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image
from pycocotools import mask as coco

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
EVIDENCE = ROOT / "evidence"
REV = "1f498f7bd6a85ef5f204c592b41ac881eab61005"
FOLDS = [
    (2656, 192, 280039274, "84428c1abae5015baf6b324f4927fe8558bbb6610137eb047a335aae7d040f25"),
    (2523, 48, 264174099, "a779daf86cd3ebd25e885e50ec131b7d05e53ad3a6ada21e387d4bc2f9d2b3d8"),
    (2722, 96, 289256878, "5684f09517e81ff18e570608a54741e4e6715a93cbe08e32dbec3d60513457a0"),
]
TYPES = (1, 4)
NAMES = ("inflammatory", "epithelial")


def file_hash(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def rank(key):
    return hashlib.sha256(key.encode()).hexdigest()


def write_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")


def source(fold, size, digest):
    name = f"fold{fold}-00000-of-00001.parquet"
    path = DATA / name
    if path.is_file():
        if path.stat().st_size == size and file_hash(path) == digest:
            return path
        raise ValueError(f"Invalid existing source {path}")
    tmp = path.with_suffix(".partial")
    url = f"https://huggingface.co/datasets/RationAI/PanNuke/resolve/{REV}/data/{name}"
    sys.path.insert(0, str(ROOT.parents[1] / "projects/yolov13/scripts"))
    from download import request_range

    block = 2 * 1024 * 1024
    offset = tmp.stat().st_size if tmp.exists() else 0
    def chunk(start):
        return request_range(f"{url}?chunk={start}", start, min(start + block, size) - 1)

    with tmp.open("ab") as output, ThreadPoolExecutor(max_workers=16) as pool:
        for part in pool.map(chunk, range(offset, size, block)):
            output.write(part)
    if tmp.stat().st_size != size or file_hash(tmp) != digest:
        raise ValueError(f"Checksum mismatch in {tmp}")
    tmp.rename(path)
    return path


def extract(fold, path, total, count):
    ids = sorted(range(total), key=lambda i: rank(f"pannuke-pilot-v1/{fold}/{i}"))[:count]
    return materialize(fold, path, total, ids)


def materialize(fold, path, total, ids):
    """Decode specified mirror rows using the same coordinate and instance conventions."""
    import pyarrow.parquet as pq

    selected = set(ids)
    pqfile = pq.ParquetFile(path)
    assert pqfile.metadata.num_rows == total
    offset = 0
    rows = []
    for batch in pqfile.iter_batches(batch_size=32):
        for i in sorted(selected.intersection(range(offset, offset + batch.num_rows))):
            record = batch.slice(i - offset, 1).to_pylist()[0]
            key = f"f{fold}-{i:04}"
            rgb = np.asarray(Image.open(io.BytesIO(record["image"]["bytes"])).convert("RGB"))
            assert rgb.shape == (256, 256, 3)
            Image.fromarray(rgb).save(DATA / f"{key}.png")
            labels = []
            for category, item in zip(record["categories"], record["instances"], strict=True):
                if category not in TYPES:
                    continue
                mask = np.asarray(Image.open(io.BytesIO(item["bytes"]))).astype(bool)
                assert mask.shape == (256, 256) and mask.any()
                rle = coco.encode(np.asfortranarray(mask, dtype=np.uint8))
                box = coco.toBbox(rle).astype(int).tolist()
                labels.append(dict(type=category, box=box, rle=rle["counts"].decode()))
            write_json(DATA / f"{key}.json", labels)
            rows.append(dict(id=key, fold=fold, row=i, tissue=record["tissue"],
                             rgb_sha256=hashlib.sha256(rgb.tobytes()).hexdigest(),
                             labels_sha256=file_hash(DATA / f"{key}.json"),
                             counts=[sum(t["type"] == c for t in labels) for c in TYPES]))
        offset += batch.num_rows
    assert len(rows) == len(ids)
    return rows


def banks(rows):
    used = set()
    result = []
    for b in range(3):
        bank = []
        for category in TYPES:
            candidates = []
            for row in rows:
                key = row["id"]
                if key in used:
                    continue
                for j, obj in enumerate(json.loads((DATA / f"{key}.json").read_text())):
                    x, y, w, h = obj["box"]
                    if obj["type"] == category and min(w, h) >= 6 and min(x, y) > 0 and max(x+w, y+h) < 256:
                        candidates.append((rank(f"support/{b}/{category}/{key}/{j}"), key, j, obj))
            refs = []
            for _, key, j, obj in sorted(candidates):
                if key not in used:
                    refs.append(dict(id=key, instance=j, box=obj["box"], type=category))
                    used.add(key)
                if len(refs) == 3:
                    break
            assert len(refs) == 3
            bank.append(refs)
        result.append(bank)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fetch-only", action="store_true")
    args = parser.parse_args()
    DATA.mkdir(exist_ok=True)
    rows = []
    for fold, (total, count, size, digest) in enumerate(FOLDS, 1):
        path = source(fold, size, digest)
        print(f"Verified {path.name}", flush=True)
        if not args.fetch_only:
            rows.extend(extract(fold, path, total, count))
    if not args.fetch_only:
        assert len(set(r["rgb_sha256"] for r in rows)) == len(rows), "Duplicate selected tiles"
        write_json(EVIDENCE / "split.json", dict(revision=REV, tiles=rows,
                                                  banks=banks([r for r in rows if r["fold"] == 1])))


if __name__ == "__main__":
    main()
