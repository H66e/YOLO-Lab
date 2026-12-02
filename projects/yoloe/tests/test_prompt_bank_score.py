"""Keep the paired endpoint invariant to which of three references is listed first."""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from prompt_bank_score import BANKS, CATEGORIES, SINGLES, paired_effects


def test_pool_vs_mean_of_three_separately_scored_singletons():
    def row(ap):
        return {"metrics": {"AP": ap}, "per_class_AP": {str(cat): ap for cat in CATEGORIES.values()}}

    conditions = {}
    for i, bank in enumerate(BANKS):
        for offset, mode in enumerate(SINGLES):
            conditions[f"{bank}-{mode}"] = row([.125, .25, .375][(offset + i) % 3])
        conditions[f"{bank}-pooled"] = row(.5 if i == 0 else .25 if i == 1 else .125)
    effects = paired_effects(conditions)
    assert effects["overall"]["positive_banks"] == 1
    assert effects["overall"]["median"] == pytest.approx(-12.5)
    assert effects["banks"]["B2"]["delta"] == 0
    assert effects["banks"]["B1"]["mean_single_ap"] == 25
    assert effects["banks"]["B2"]["delta_vs_best_single"] == -12.5
    assert effects["per_class"]["bus"]["max"] == 25
