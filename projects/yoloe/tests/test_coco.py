"""Check the memory-bounded COCO replay against the standard evaluator."""

import contextlib
import io
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from pycocotools import mask as mask_api
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from evaluate_coco import METRICS, evaluate


def tiny_mask(x, y):
    mask = np.zeros((128, 128), dtype=np.uint8, order="F")
    mask[y : y + 4, x : x + 4] = 1
    rle = mask_api.encode(mask)
    return {"size": rle["size"], "counts": rle["counts"].decode("ascii")}


def standard(gt, rows, kind):
    api = COCOeval(gt, gt.loadRes(rows), kind)
    api.params.imgIds = [1]
    api.evaluate()
    api.accumulate()
    api.summarize()
    return dict(zip(METRICS, api.stats))


def test_grouped_replay_with_sparse_masks_and_empty_categories():
    # Nine classes cross the group-of-eight boundary; class 8 is missed and class 9 has no GT.
    gt = COCO()
    gt.dataset = {
        "images": [{"id": 1, "width": 128, "height": 128}],
        "categories": [{"id": i, "name": str(i)} for i in range(1, 10)],
        "annotations": [
            {
                "id": i,
                "image_id": 1,
                "category_id": i,
                "iscrowd": 0,
                "area": 16,
                "bbox": [i, i, 4, 4],
                "segmentation": tiny_mask(i, i),
            }
            for i in range(1, 9)
        ],
    }
    gt.createIndex()
    groups = defaultdict(list)
    for i in range(1, 8):
        groups[i].append(
            {
                "image_id": 1,
                "category_id": i,
                "score": 0.8,
                "bbox": [i, i, 4, 4],
                "segmentation": tiny_mask(i, i),
            }
        )
    # A high-scoring small false-positive mask with a deliberately overlarge detection box.
    groups[1].append(
        {
            "image_id": 1,
            "category_id": 1,
            "score": 0.99,
            "bbox": [0, 0, 128, 128],
            "segmentation": tiny_mask(80, 80),
        }
    )
    rows = [r for predictions in groups.values() for r in predictions]
    with contextlib.redirect_stdout(io.StringIO()):
        for kind, omit in (("bbox", "segmentation"), ("segm", "bbox")):
            measured = evaluate(gt, groups, [1], kind)
            only_task_fields = [{k: v for k, v in r.items() if k != omit} for r in rows]
            assert measured["metrics"] == standard(gt, only_task_fields, kind)
            assert measured["per_class_AP"]["8"] == 0
            assert measured["per_class_AP"]["9"] is None
        wrong_area = standard(gt, [dict(r) for r in rows], "segm")
        assert measured["metrics"]["AP_small"] < wrong_area["AP_small"]
