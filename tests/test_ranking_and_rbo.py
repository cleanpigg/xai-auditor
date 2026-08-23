"""Unit tests for ranking metrics, Kendall Tau, and Rank-Biased Overlap (RBO)."""

import unittest
from xai_auditor.metrics.ranking import (
    kendall_tau_distance,
    rank_biased_overlap,
    top_k_jaccard_similarity,
)


class TestRankingAndRBO(unittest.TestCase):
    """Test suite for ranking metrics and RBO implementation."""

    def test_top_k_jaccard_similarity(self):
        list_a = ["f1", "f2", "f3", "f4", "f5"]
        list_b = ["f1", "f2", "f6", "f7", "f8"]

        # Top-2: {"f1", "f2"} vs {"f1", "f2"} -> Jaccard = 1.0
        self.assertAlmostEqual(top_k_jaccard_similarity(list_a, list_b, k=2), 1.0, places=4)

        # Top-3: {"f1", "f2", "f3"} vs {"f1", "f2", "f6"} -> Intersection=2, Union=4 -> 0.5
        self.assertAlmostEqual(top_k_jaccard_similarity(list_a, list_b, k=3), 0.5, places=4)

        # Disjoint
        list_c = ["a", "b", "c"]
        list_d = ["x", "y", "z"]
        self.assertAlmostEqual(top_k_jaccard_similarity(list_c, list_d, k=3), 0.0, places=4)

    def test_rbo_identical_lists(self):
        # Two identical lists should have RBO = 1.0
        list_a = ["a", "b", "c", "d", "e"]
        list_b = ["a", "b", "c", "d", "e"]
        rbo = rank_biased_overlap(list_a, list_b, p=0.9)
        self.assertAlmostEqual(rbo, 1.0, places=5)

    def test_rbo_disjoint_lists(self):
        # Two completely disjoint lists should have RBO = 0.0
        list_a = ["a", "b", "c", "d"]
        list_b = ["w", "x", "y", "z"]
        rbo = rank_biased_overlap(list_a, list_b, p=0.9)
        self.assertAlmostEqual(rbo, 0.0, places=5)

    def test_rbo_top_weighted_property(self):
        # RBO is top-weighted: swapping top items penalizes score more heavily
        # than swapping bottom items.
        base = ["a", "b", "c", "d", "e", "f"]
        top_swapped = ["b", "a", "c", "d", "e", "f"]
        bottom_swapped = ["a", "b", "c", "d", "f", "e"]

        rbo_top = rank_biased_overlap(base, top_swapped, p=0.8)
        rbo_bottom = rank_biased_overlap(base, bottom_swapped, p=0.8)

        # Bottom swap should retain higher similarity than top swap
        self.assertGreater(rbo_bottom, rbo_top)

    def test_rbo_persistence_parameter_validation(self):
        list_a = ["a", "b"]
        list_b = ["a", "b"]
        with self.assertRaises(ValueError):
            rank_biased_overlap(list_a, list_b, p=0.0)
        with self.assertRaises(ValueError):
            rank_biased_overlap(list_a, list_b, p=1.0)

    def test_kendall_tau_distance(self):
        perm_a = [1, 2, 3, 4]
        perm_b = [1, 2, 3, 4]
        self.assertAlmostEqual(kendall_tau_distance(perm_a, perm_b), 0.0, places=4)

        # Reversed permutation: all pairs discordant -> distance = 1.0
        perm_c = [4, 3, 2, 1]
        self.assertAlmostEqual(kendall_tau_distance(perm_a, perm_c), 1.0, places=4)


if __name__ == "__main__":
    unittest.main()
