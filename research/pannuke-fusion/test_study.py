import unittest

import numpy as np
import torch

from candidate_score import auc
from calibrate_scores import background_samples, counts as calibrated_counts, features as score_features, optimize, predict, select
from candidate_engine import DEFAULT, one_tile, parameters as validate_parameters
from model import Fusion, parameters
from promptfusion import PromptChannelBias, condition_bias
from prompt_stage_score import stage_c_route
from score import match, metrics
from switch_audit import equal_counts
from switch_score import paired_counts, statistics
from typing_study import assign, confusion, fit_offset, proposal_union, recalls


class StudyTests(unittest.TestCase):
    def test_revised_film_gate_accepts_either_prespecified_head_contrast(self):
        def result(change, lower):
            return dict(delta=[change], ci95=[[lower, change+.01]])
        contrasts = {"film_minus_head": result(.02, .01),
                     "hyperace+film_minus_head": result(.03, .01),
                     "hyperace+film+bias_minus_head": result(.01, -.01)}
        estimates = {"head": {"auc": [.58]}, "hyperace+film": {"auc": [.61]}}
        self.assertEqual(stage_c_route(contrasts, estimates), "e")
        contrasts["hyperace+film_minus_head"] = result(.03, -.01)
        self.assertEqual(stage_c_route(contrasts, estimates), "inconclusive")
        contrasts["hyperace+film_minus_head"] = result(.029, .01)
        self.assertEqual(stage_c_route(contrasts, estimates), "d")

    def test_prompt_bias_is_identity_and_can_learn_on_each_scale(self):
        head = torch.nn.Module()
        head.cv3 = torch.nn.ModuleList([torch.nn.Identity() for _ in range(3)])
        bias = PromptChannelBias()
        prompts = torch.randn(2, 1, 512)
        features = torch.randn(2, 512, 2, 2)
        with condition_bias(head, bias, prompts):
            outputs = [tower(features) for tower in head.cv3]
            self.assertTrue(all(torch.equal(x, features) for x in outputs))
            sum(x.square().mean() for x in outputs).backward()
        self.assertGreater(bias.lam.grad.abs().item(), 0)
        with torch.no_grad():
            bias.lam.fill_(1)
        with condition_bias(head, bias, prompts):
            conditioned = [tower(features) for tower in head.cv3]
            self.assertTrue(all(not torch.equal(x, features) for x in conditioned))
            self.assertFalse(torch.equal(conditioned[0][0]-features[0], conditioned[0][1]-features[1]))
        self.assertTrue(all(torch.equal(tower(features), features) for tower in head.cv3))

    def test_typing_union_preserves_original_streams_and_shared_identity(self):
        streams = [np.array([4, 1]), np.array([1, 7])]
        anchors, flags = proposal_union(streams)
        np.testing.assert_equal(anchors, [1, 4, 7])
        np.testing.assert_equal(flags, [3, 1, 2])
        np.testing.assert_equal(streams, [[4, 1], [1, 7]])
        np.testing.assert_equal(assign([-1., 0., 1.], 0), [1, 1, 0])
        a = confusion([0, 1, 0], assign([-1., 0., 1.], 0))
        b = confusion([0, 1, 0], assign([-1., 0., 1.], 1))
        np.testing.assert_equal(a.sum(1), b.sum(1))

    def test_offset_search_matches_exhaustive_balanced_bank_objective(self):
        banks = [(np.array([2., 3., 0., 1.]), np.array([0, 0, 1, 1])),
                 (np.array([4., 4., 4., -1., 2.]), np.array([0, 0, 0, 1, 1]))]
        d = np.unique(np.concatenate([b[0] for b in banks]))
        grid = np.unique(np.r_[0., np.nextafter(d[0], -np.inf), (d[:-1]+d[1:])/2, d[-1]])
        values = [np.mean([recalls(confusion(y, assign(x, t))).mean() for x, y in banks]) for t in grid]
        expected = min([t for t, v in zip(grid, values) if v >= max(values)-1e-12], key=lambda t: (abs(t), t))
        fit = fit_offset(banks)
        self.assertEqual(fit["delta"], expected)
        self.assertAlmostEqual(fit["balanced_accuracy"], max(values))
        tied = fit_offset([(np.ones(2), np.array([0, 1]))])
        self.assertEqual(tied["delta"], 0.)
        self.assertEqual(tied["balanced_accuracy"], .5)

    def test_hard_background_sampling_excludes_positives_and_retains_random_examples(self):
        logits = np.column_stack((np.arange(400), -np.arange(400)))
        pool = np.arange(300)
        sample = background_samples(pool, logits, "rank-hard", np.random.default_rng(1))
        self.assertEqual(len(set(sample)), 256)
        self.assertTrue(set(range(172, 300)) <= set(sample))
        self.assertTrue(set(sample) <= set(pool))
        self.assertTrue(np.any(sample < 172))

    def test_joint_scoring_removes_duplicate_type_outputs(self):
        boxes = np.array([[0, 0, 2, 2], [0, 0, 2, 2], [3, 3, 5, 5]], np.float32)
        logits = np.array([[3., 1.], [2., 1.], [1., 3.]])
        fitted = dict(method="raw", mean=[0, 0], scale=[1, 1],
                      coefficients=[[0, 1, 0], [0, 0, 1], [0, 0, 0]])
        selected = select(boxes, logits, fitted, .5)
        self.assertEqual([a.tolist() for a in selected], [[0], [2]])
        self.assertFalse(set(selected[0]) & set(selected[1]))
        # A prediction that matches the wrong type counts as FP, not a correct detection.
        iou = np.array([[.9, 0], [.8, 0], [0, .9]])
        np.testing.assert_equal(calibrated_counts(selected, iou, np.array([1, 0])), [[0, 1, 1], [0, 1, 1]])

    def test_rank_features_preserve_ties_and_ignore_prompt_offset(self):
        logits = np.array([[1., 3.], [1., 2.], [2., 1.]])
        a = score_features(logits, "rank")
        np.testing.assert_equal(a[:, 2:], [[.25, 1], [.25, .5], [1, 0]])
        np.testing.assert_equal(a[:, 2:], score_features(logits + [8, -4], "rank")[:, 2:])

    def test_calibrator_learns_all_three_classes(self):
        x = np.array([[-3., -3.], [-4., -4.], [4., -3.], [3., -4.], [-3., 4.], [-4., 3.]])
        y = np.array([0, 0, 1, 1, 2, 2])
        fitted = optimize(x, y) | {"method": "raw"}
        probability = predict(x, fitted)
        np.testing.assert_equal(probability.argmax(1), y)
        np.testing.assert_allclose(probability.sum(1), 1.)

    def test_overlap_tie_uses_one_to_one_and_strict_cutoff(self):
        iou = np.array([[0.9, 0.58], [0.51, 0.50]])
        np.testing.assert_allclose(match(iou, 2, 2), [2, 0, 0, 1.09, 0, 1])
        self.assertEqual(match(np.array([[0.5]]), 1, 1), [0, 1, 1, 0, 0, 1])

    def test_candidate_filter_changes_detections_but_not_fixed_ranking(self):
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
