"""Compare which nuclei survive when the two prompts have equal prediction counts."""

import numpy as np

from prepare import TYPES, file_hash, write_json
from score import rle
from switch_score import FIELDS, load_inputs, matched_masks, paired_counts, rows, statistics
from switch_study import OUT, SEEDS


def equal_counts(a, b):
    k = min(len(a), len(b))
    return [sorted(items, key=lambda pair: -pair[0])[:k] for items in (a, b)]


def main():
    ground, source = load_inputs()
    pos = {key: i for i, key in enumerate(ground)}
    with np.load(OUT / "tile_counts.npz") as archive:
        assert archive["ids"].tolist() == list(pos)
        original = archive["unseen_hyperace"][:, :, 1]
    controlled = np.full_like(original, np.nan)
    budgets = np.full(original.shape[:3], -1)
    for s, seed in enumerate(SEEDS):
        path = OUT / "unseen" / f"hyperace-{seed}.jsonl.gz"
        assert file_hash(path) == source["runs"][f"hyperace-{seed}"]["streams"]["unseen"]
        pending = {}
        for key, bank, shots, c, objects in rows(path):
            if shots != 3:
                continue
            pair = pending.setdefault((key, bank), {})
            assert c not in pair
            pair[c] = objects
            if len(pair) != 2:
                continue
            groups = equal_counts(*(pair[category] for category in TYPES))
            labels, gt = ground[key]
            hits = [matched_masks([rle(item[1]) for item in group], gt) for group in groups]
            index = (s, bank, pos[key])
            assert budgets[index] == -1
            budgets[index] = len(groups[0])
            controlled[index] = paired_counts(labels, np.stack(hits), [len(group) for group in groups])
            del pending[key, bank]
        assert not pending
    assert np.isfinite(controlled).all() and np.all(budgets >= 0)
    own = FIELDS.index("own_predictions")
    assert np.all(controlled[..., own] == budgets[..., None])
    assert np.all(controlled[..., :4].sum(-1) == original[..., :4].sum(-1))
    before = statistics(original.sum(axis=2))["recall_gain"]
    after = statistics(controlled.sum(axis=2))["recall_gain"]
    write_json(OUT / "equal_counts.json", dict(
        tile_bank_seed_pairs=int(budgets.size), pairs_with_zero_budget=int((budgets == 0).sum()),
        mean_predictions_per_prompt_by_bank=original[..., own].mean(axis=(0, 2)).tolist(),
        mean_shared_budget_by_bank=budgets.mean(axis=(0, 2)).tolist(),
        original_gain_by_bank=before.mean(axis=0).tolist(), equal_count_gain_by_bank=after.mean(axis=0).tolist(),
        original_gain=before.mean(axis=(0, 1)).tolist(), equal_count_gain=after.mean(axis=(0, 1)).tolist(),
        equal_count_gain_by_seed=after.mean(axis=1).tolist()))


if __name__ == "__main__":
    main()
