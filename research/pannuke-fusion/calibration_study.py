"""Prepare disjoint images and collect frozen geometry/logits for score calibration."""
import argparse
import gzip
import json

import numpy as np
from pycocotools import mask as coco

from prepare import DATA, EVIDENCE, FOLDS, ROOT, TYPES, file_hash, rank, write_json
from score import rle
from switch_study import mixed_tiles, verify_supports

OUT = EVIDENCE / "score-calibration"
SEEDS = (17, 31)


def prepare():
    pilot_path, switch_path = EVIDENCE / "split.json", EVIDENCE / "switch/split.json"
    pilot, switch = [json.loads(p.read_text()) for p in (pilot_path, switch_path)]
    previous = pilot["tiles"] + switch["supports"] + switch["queries"]
    used = {r["rgb_sha256"] for r in previous}
    selected, flow = {}, {}
    for fold, count in ((1, 96), (2, 128)):
        pool, info = mixed_tiles(fold, previous)
        rows = []
        for row in sorted(pool, key=lambda r: rank(f"calibration-v1/{fold}/{r['row']}")):
            if row["rgb_sha256"] not in used:
                used.add(row["rgb_sha256"])
                rows.append(row)
            if len(rows) == count:
                break
        assert len(rows) == count, "Insufficient unused mixed images"
        selected[fold], flow[fold] = rows, info | {"selected": len(rows)}
    parts = dict(fit=selected[1][:64], calibration=selected[1][64:], test=selected[2])
    OUT.mkdir(exist_ok=True)
    path = OUT / "truth.jsonl.gz"
    with path.open("wb") as raw, gzip.GzipFile(filename="", fileobj=raw, mode="wb", mtime=0) as stream:
        for rows in parts.values():
            for row in rows:
                labels = json.loads((DATA / (row["id"] + ".json")).read_text())
                stream.write((json.dumps([row["id"], [[o["type"], o["rle"]] for o in labels]],
                                         separators=(",", ":")) + "\n").encode())
    write_json(OUT / "split.json", dict(parts=parts, banks=switch["banks"], supports=switch["supports"],
               sources={str(i): FOLDS[i-1][-1] for i in (1, 2)}, flow=flow,
               previous={str(p.relative_to(ROOT)): file_hash(p) for p in (pilot_path, switch_path)},
               truth_sha256=file_hash(path), protocol_sha256=file_hash(ROOT / "calibration/PROTOCOL.md")))
    print({k: len(v) for k, v in parts.items()}, flush=True)


def inputs():
    split = json.loads((OUT / "split.json").read_text())
    assert file_hash(ROOT / "calibration/PROTOCOL.md") == split["protocol_sha256"]
    for path, digest in split["previous"].items():
        assert file_hash(ROOT / path) == digest
    assert file_hash(OUT / "truth.jsonl.gz") == split["truth_sha256"]
    with gzip.open(OUT / "truth.jsonl.gz", "rt") as stream:
        ground = {key: (np.array([TYPES.index(c) for c, _ in objs]), [rle(s) for _, s in objs])
                  for key, objs in map(json.loads, stream)}
    return split, ground


def infer(part):
    import torch
    from ultralytics.utils import ops
    from candidate_infer import N_ANCHORS, THREE_SHOT, geometry, prompt_check
    from experiment import Cohort, QUERIES
    from model import SIZE, adapter, open_model

    torch.set_num_threads(2)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    split, ground = inputs()
    fits_hash = None
    if part == "test":
        fits = json.loads((OUT / "fits.json").read_text())
        assert len(fits["models"]) == 18
        assert fits["split_sha256"] == file_hash(OUT / "split.json")
        assert fits["development_sha256"] == file_hash(OUT / "development.json")
        fits_hash = file_hash(OUT / "fits.json")
    rows = split["parts"]["test"] if part == "test" else split["parts"]["fit"] + split["parts"]["calibration"]
    ids = [r["id"] for r in rows]
    verify_supports(split["banks"], split["supports"])
    previous = json.loads((EVIDENCE / "switch/inference.json").read_text())
    with torch.inference_mode():
        cohort = Cohort(open_model(), dict(tiles=rows, banks=split["banks"]), [1, 2])
        records = {}
        for seed in SEEDS:
            name = f"hyperace-{seed}"
            checkpoint = ROOT / "runs/lower-lr" / (name + ".pt")
            digest = file_hash(checkpoint)
            assert digest == previous["runs"][name]["checkpoint_sha256"]
            model = open_model()
            head, fusion = model.model[-1], adapter("hyperace", model)
            state = torch.load(checkpoint, map_location="cuda", weights_only=True)
            head.load_state_dict(state["head"])
            fusion.load_state_dict(state["fusion"])
            areas, intersections, boxes_all, logits_all = [], [], [], []
            max_error = 0.
            for start in range(0, len(ids), 4):
                keys = ids[start:start+4]
                decoded, logits, proto, error = prompt_check(head, fusion(cohort.features_for(keys)),
                                                            cohort.prompts[None].expand(len(keys), -1, -1))
                max_error = max(max_error, error)
                for i, key in enumerate(keys):
                    boxes = ops.xywh2xyxy(decoded[i, :4].T)
                    area, inter, _ = geometry(proto[i], decoded[i, 4+len(QUERIES):].T,
                                              (boxes * (256 / SIZE)).clamp(0, 256), ground[key][1],
                                              check_coco=(key == ids[0]))
                    boxes_all.append(boxes.cpu().numpy())
                    logits_all.append(logits[i, THREE_SHOT].T.reshape(-1, 3, 2).cpu().numpy())
                    areas.append(area)
                    intersections.append(inter)
                if start % 32 == 0:
                    print(part, seed, start+len(keys), "/", len(ids), flush=True)
            path = OUT / f"{part}-{seed}.npz"
            np.savez_compressed(path, ids=np.array(ids), boxes=np.stack(boxes_all), logits=np.stack(logits_all),
                                area=np.stack(areas), intersection=np.concatenate(intersections),
                                gt_offsets=np.cumsum([0]+[len(x) for x in intersections]))
            records[str(seed)] = dict(evidence_sha256=file_hash(path), checkpoint_sha256=digest,
                                     anchors_per_image=N_ANCHORS, images=len(ids), max_permutation_error=max_error,
                                     independently_checked_coco_masks=N_ANCHORS)
            del model, fusion, state
    write_json(OUT / (part + ".json"), dict(split_sha256=file_hash(OUT / "split.json"),
                frozen_fits_sha256=fits_hash, runs=records,
                environment=dict(torch=torch.__version__, cuda=torch.version.cuda,
                                 device=torch.cuda.get_device_name(), input_size=SIZE, tf32=False),
                code_sha256={name: file_hash(ROOT / name) for name in
                             ("calibration_study.py", "candidate_infer.py", "experiment.py", "model.py")}))


def arrays(part, seed):
    manifest = json.loads((OUT / (part + ".json")).read_text())
    assert manifest["split_sha256"] == file_hash(OUT / "split.json")
    path = OUT / f"{part}-{seed}.npz"
    assert file_hash(path) == manifest["runs"][str(seed)]["evidence_sha256"]
    with np.load(path) as archive:
        return {key: archive[key] for key in archive.files}


def overlap(data, i, annotations):
    a, b = data["gt_offsets"][i:i+2]
    inter = data["intersection"][a:b].T.astype(np.int32)
    union = data["area"][i, :, None] + coco.area(annotations).astype(np.int32) - inter
    return np.divide(inter, union, out=np.zeros_like(inter, dtype=float), where=union > 0)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("prepare", "development", "test"))
    stage = parser.parse_args().stage
    prepare() if stage == "prepare" else infer(stage)
