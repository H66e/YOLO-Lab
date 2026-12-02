import unittest

import numpy as np
import torch

from model import Fusion, parameters
from score import match, metrics


class StudyTests(unittest.TestCase):
    def test_overlap_tie_uses_one_to_one_and_strict_cutoff(self):
        iou = np.array([[0.9, 0.58], [0.51, 0.50]])
        np.testing.assert_allclose(match(iou, 2, 2), [2, 0, 0, 1.09, 0, 1])
        self.assertEqual(match(np.array([[0.5]]), 1, 1), [0, 1, 1, 0, 0, 1])

    def test_absent_targets_and_empty_tiles_contribute_to_count_error(self):
        rows = [match(None, 2, 0), match(None, 0, 1), match(None, 0, 0)]
        scored = metrics(np.sum(rows, axis=0))
        self.assertEqual(scored["count_mae"], 1)
        self.assertEqual(scored["pq"], 0)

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
