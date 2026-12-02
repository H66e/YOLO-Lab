import unittest

import numpy as np
import torch

from candidate_score import auc
from dashboard_engine import DEFAULT, one_tile, parameters as validate_parameters
from model import Fusion, parameters
from score import match, metrics
from switch_audit import equal_counts
from switch_score import paired_counts, statistics


class StudyTests(unittest.TestCase):
    def test_overlap_tie_uses_one_to_one_and_strict_cutoff(self):
        iou = np.array([[0.9, 0.58], [0.51, 0.50]])
        np.testing.assert_allclose(match(iou, 2, 2), [2, 0, 0, 1.09, 0, 1])
        self.assertEqual(match(np.array([[0.5]]), 1, 1), [0, 1, 1, 0, 0, 1])

    def test_dashboard_filter_changes_detections_but_not_fixed_ranking(self):
        boxes = np.array([[0,0,2,2], [0,0,2,2], [3,3,5,5]], dtype=np.float32)
        prob = np.array([[.9,.1], [.75,.2], [.06,.9]], dtype=np.float32)
        logits = np.log(prob/(1-prob))
        iou = np.array([[.85,0], [.90,0], [0,.90]])
        labels = np.array([0,1])
        original = one_tile(DEFAULT, boxes, prob, logits, iou, labels)
        stricter = one_tile(DEFAULT | {"confidence":1.0}, boxes, prob, logits, iou, labels)
        self.assertEqual(original["classes"][0]["detections"], 2)
        self.assertEqual(stricter["classes"][0]["detections"], 0)
        self.assertEqual(original["auc"], stricter["auc"])
        self.assertEqual(one_tile(DEFAULT | {"mask_iou":1.0}, boxes, prob, logits, iou, labels)["auc"], None)
        with self.assertRaises(ValueError):
            validate_parameters(DEFAULT | {"confidence":float("nan")})

    def test_independent_confidence_preserves_old_records_and_other_type(self):
        self.assertEqual(validate_parameters(DEFAULT), DEFAULT)
        p = validate_parameters(DEFAULT | {"confidence_epithelial":.8})
        boxes = np.array([[0,0,2,2], [3,3,5,5]], dtype=np.float32)
        prob = np.array([[.7,.3], [.2,.6]], dtype=np.float32)
        logits = np.log(prob/(1-prob))
        iou = np.array([[.8,0], [0,.8]])
        labels = np.array([0,1])
        before = one_tile(DEFAULT, boxes, prob, logits, iou, labels)
        after = one_tile(p, boxes, prob, logits, iou, labels)
        self.assertEqual(before["classes"][0], after["classes"][0])
        self.assertEqual(after["classes"][1]["detections"], 0)
        self.assertEqual(before["auc"], after["auc"])
        with self.assertRaises(ValueError):
            validate_parameters(DEFAULT | {"confidence_epithelial":-1})

    def test_nucleus_ranking_ties_missing_types_and_swapped_prompt(self):
        i, e = np.array([2., 3.]), np.array([1., 2.])
        self.assertEqual(auc(i, e), .875)
        self.assertEqual(auc(-i, -e), .125)
        self.assertEqual(auc(np.ones(2), np.ones(3)), .5)
        self.assertTrue(np.isnan(auc(i, np.array([]))))

    def test_absent_targets_and_empty_tiles_contribute_to_count_error(self):
        rows = [match(None, 2, 0), match(None, 0, 1), match(None, 0, 0)]
        scored = metrics(np.sum(rows, axis=0))
        self.assertEqual(scored["count_mae"], 1)
        self.assertEqual(scored["pq"], 0)

    def test_switch_follows_instance_identity_across_prompts(self):
        labels = np.array([0, 0, 0, 0, 1])
        hits = np.array([[0.7, 0.9, 0, 0, 0], [0.8, 0, 0.6, 0, 0.8]])
        counts = paired_counts(labels, hits, (2, 3))
        np.testing.assert_equal(counts[:, :4], [[1, 1, 1, 1], [1, 0, 0, 0]])
        np.testing.assert_equal(statistics(counts)["recall_gain"], [0, 1])
        flipped = paired_counts(labels, hits[::-1], (3, 2))
        np.testing.assert_equal(statistics(flipped)["recall_gain"], [0, -1])
        identical = paired_counts(labels, hits[[0, 0]], (2, 2))
        np.testing.assert_equal(statistics(identical)["recall_gain"], [0, 0])

    def test_equal_count_audit_keeps_highest_score_and_zero_budget_pairs(self):
        first = [(0.6, "a"), (0.9, "b"), (0.9, "c")]
        second = [(0.7, "d")]
        self.assertEqual(equal_counts(first, second), [[(0.9, "b")], second])
        self.assertEqual(equal_counts(first, []), [[], []])

    def test_adapters_match_initial_features_and_capacity(self):
        levels = [torch.randn(1, c, s, s) for c, s in [(128, 16), (256, 8), (512, 4)]]
        counts = []
        for arm in ("conv", "hyperace"):
            block = Fusion(arm, [128, 256, 512]).eval()
            for x, y in zip(levels, block(levels)):
                self.assertTrue(torch.equal(x, y))
            counts.append(parameters(block))
        self.assertLess(abs(counts[0]/counts[1]-1), 0.1)


if __name__ == "__main__":
    unittest.main()
