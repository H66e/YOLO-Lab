"""Exercise the Fixed-AP global cap, including unknown and non-exhaustive LVIS labels."""

from array import array
from collections import defaultdict
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from score_lvis import LVIS, fixed_ap, indexed, official_eval, top_detections


def test_partition_keeps_federated_semantics_and_stable_global_top_k():
    images = [
        {"id": 1, "neg_category_ids": [], "not_exhaustive_category_ids": [1]},
        {"id": 2, "neg_category_ids": [1], "not_exhaustive_category_ids": []},
        {"id": 3, "neg_category_ids": [], "not_exhaustive_category_ids": []},
    ]
    cats = [{"id": i, "frequency": f} for i, f in [(1, "r"), (2, "f"), (3, "c")]]
    gts = [
        {"id": i, "image_id": 1, "category_id": i, "bbox": [2, 2, 5, 5], "area": 25}
        for i in [1, 2]
    ]
    pools = defaultdict(lambda: array("d"))
    # The unknown image still uses a global top-K slot. A score tie must keep the earlier box.
    for category, image, score, xy in [
        (1, 3, 0.99, 9),
        (1, 2, 0.95, 9),
        (1, 1, 0.90, 2),
        (2, 1, 0.80, 2),
        (2, 1, 0.80, 12),
    ]:
        pools[category].extend([image, score, xy, xy, 5, 5])
    split, ap = fixed_ap(
        {"images": images, "categories": cats, "annotations": gts}, pools, limit=2
    )
    rows = [
        row for cat in cats for row in top_detections(pools[cat["id"]], cat["id"], 2)
    ]
    all_at_once = official_eval(indexed(LVIS, images, cats, gts), rows)
    assert split == pytest.approx(all_at_once.results, abs=1e-14)
    assert ap["1"] == 0
    assert ap["2"] == pytest.approx(1)
    assert ap["3"] is None
