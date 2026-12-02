"""Decode all YOLOE anchors and archive exact mask overlaps before any score filter."""
import argparse
import json

import numpy as np
import torch
from pycocotools import mask as coco
from ultralytics.utils import ops

from experiment import Cohort, QUERIES
from model import SIZE, adapter, open_model
from prepare import EVIDENCE, ROOT, TYPES, file_hash, write_json
from switch_score import load_inputs
from switch_study import ARMS, OUT as SWITCH, SEEDS, verify_supports

OUT = EVIDENCE / "candidates"
N_ANCHORS = 48**2 + 24**2 + 12**2
THREE_SHOT = [QUERIES.index((b, 3, c)) for b in range(3) for c in TYPES]


def prompt_check(head, levels, prompts):
    head.nc = len(QUERIES)
    decoded, (raw, _, proto) = head(levels.copy(), prompts)
    reverse, (_, _, reversed_proto) = head(levels.copy(), prompts.flip(1))
    first_mask = 4 + head.nc
    assert torch.equal(decoded[:, :4], reverse[:, :4])
    assert torch.equal(decoded[:, first_mask:], reverse[:, first_mask:])
    assert torch.equal(proto, reversed_proto)
    perm_error = (decoded[:, 4:first_mask] - reverse[:, 4:first_mask].flip(1)).abs().max().item()
    assert perm_error <= 1e-6
    logits = torch.cat([level[:, 4*head.reg_max:].flatten(2) for level in raw], dim=2)
    torch.testing.assert_close(logits.sigmoid(), decoded[:, 4:first_mask], rtol=1e-6, atol=1e-7)
    assert decoded.shape[-1] == N_ANCHORS and torch.isfinite(decoded).all() and torch.isfinite(logits).all()
    return decoded, logits, proto, perm_error


def geometry(proto, coeff, boxes, annotations, check_coco=False):
    target_np = coco.decode(annotations)
    targets = torch.from_numpy(np.ascontiguousarray(target_np.transpose(2, 0, 1))).cuda().float().flatten(1)
    sizes, overlaps = [], []
    for start in range(0, len(boxes), 96):
        block = slice(start, start + 96)
        masks = ops.process_mask_native(proto, coeff[block], boxes[block], (256, 256))
        flat = masks.flatten(1).float()
        sizes.append(flat.sum(1, dtype=torch.int32))
        overlaps.append((targets @ flat.T).to(torch.int32))
        if check_coco and start == 0:
            # Independent CPU RLE audit on the first chunk, including empty candidates.
            encoded = coco.encode(np.asfortranarray(masks.byte().cpu().numpy().transpose(1, 2, 0)))
            inter = overlaps[-1].cpu().numpy().T
            union = sizes[-1].cpu().numpy()[:, None] + coco.area(annotations).astype(int) - inter
            np.testing.assert_allclose(inter / union, coco.iou(encoded, annotations, [0]*len(annotations)), atol=1e-12)
    area = torch.cat(sizes).cpu().numpy()
    intersection = torch.cat(overlaps, dim=1).cpu().numpy()
    gt_area = coco.area(annotations).astype(np.int32)
    assert gt_area.min() > 0 and intersection.max() <= np.iinfo(np.uint16).max
    union = gt_area[:, None] + area - intersection
    # Only these anchors can affect the registered confidence and ranking endpoints.
    qualified = np.flatnonzero((2 * intersection > union).any(axis=0))
    return area, intersection.astype(np.uint16), qualified


@torch.inference_mode()
def collect(name, record, cohort, ground, limit=None):
    arm, _ = name.split("-")
    checkpoint = ROOT / "runs/lower-lr" / (name+".pt")
    assert file_hash(checkpoint) == record["checkpoint_sha256"]
    assert file_hash(EVIDENCE / "lower-lr/calibration" / (name+".json")) == record["calibration_sha256"]
    model = open_model()
    head = model.model[-1]
    fusion = adapter(arm, model)
    state = torch.load(checkpoint, map_location="cuda", weights_only=True)
    head.load_state_dict(state["head"])
    fusion.load_state_dict(state["fusion"])
    areas, intersections, retained, probabilities, raw_logits = [], [], [], [], []
    ids = list(ground)[:limit]
    max_error = 0.0
    for start in range(0, len(ids), 4):
        keys = ids[start:start+4]
        levels = fusion(cohort.features_for(keys))
        decoded, logits, proto, error = prompt_check(head, levels, cohort.prompts[None].expand(len(keys), -1, -1))
        max_error = max(max_error, error)
        for i, key in enumerate(keys):
            boxes = ops.xywh2xyxy(decoded[i, :4].T) * (256 / SIZE)
            area, inter, keep = geometry(proto[i], decoded[i, 4+len(QUERIES):].T, boxes.clamp(0, 256),
                                         ground[key][1], check_coco=(key == ids[0]))
            areas.append(area)
            intersections.append(inter)
            retained.append(keep.astype(np.uint16))
            probabilities.append(decoded[i, 4:4+len(QUERIES)][THREE_SHOT][:, keep].T.reshape(-1, 3, 2).cpu().numpy())
            raw_logits.append(logits[i, THREE_SHOT][:, keep].T.reshape(-1, 3, 2).cpu().numpy())
    if limit:
        print(f"Checked {len(ids)} tiles, {len(ids)*N_ANCHORS} candidates and swapped geometry", flush=True)
        return
    path = OUT / (name+".npz")
    temporary = path.with_suffix(".partial")
    with temporary.open("wb") as f:
        np.savez_compressed(f, ids=np.array(ids), area=np.stack(areas), intersection=np.concatenate(intersections),
                            gt_offsets=np.cumsum([0]+[x.shape[0] for x in intersections]),
                            score_offsets=np.cumsum([0]+[len(x) for x in retained]),
                            scored_anchors=np.concatenate(retained), probability=np.concatenate(probabilities),
                            logit=np.concatenate(raw_logits))
    temporary.replace(path)
    print(f"{name} completed, {len(ids)*N_ANCHORS} decoded masks", flush=True)
    return dict(checkpoint_sha256=record["checkpoint_sha256"], evidence_sha256=file_hash(path),
                candidates=len(ids)*N_ANCHORS, exact_geometry=True, max_score_permutation_error=max_error,
                coco_iou_crosscheck_masks=96)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--smoke", action="store_true", help="Check the first four tiles without saving evidence")
    args = p.parse_args()
    torch.set_num_threads(2)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    ground, previous = load_inputs()
    split = json.loads((SWITCH / "split.json").read_text())
    verify_supports(split["banks"], split["supports"])
    cohort = Cohort(open_model(), dict(tiles=split["queries"], banks=split["banks"]), [3])
    if args.smoke:
        collect("hyperace-17", previous["runs"]["hyperace-17"], cohort, ground, limit=4)
        return
    OUT.mkdir(exist_ok=True)
    results = {}
    for arm in ARMS:
        for seed in SEEDS:
            name = f"{arm}-{seed}"
            results[name] = collect(name, previous["runs"][name], cohort, ground)
    write_json(OUT / "inference.json", dict(previous_inference_sha256=file_hash(SWITCH / "inference.json"),
                                            split_sha256=previous["split_sha256"], anchors_per_tile=N_ANCHORS,
                                            bank_indices=[0, 1, 2], pan_nuke_type_ids=TYPES, runs=results))


if __name__ == "__main__":
    main()
