"""Unit tests for linear algebra, correlation, and similarity metrics."""

import math
import unittest
from xai_auditor.core.linalg import (
    cosine_similarity,
    dot_product,
    euclidean_distance,
    euclidean_norm,
    mean,
    rank_data,
    solve_linear_system_gaussian,
    solve_weighted_ridge_regression,
    std_dev,
    variance,
)
from xai_auditor.metrics.correlation import (
    pearson_correlation,
    spearman_rank_correlation,
)
from xai_auditor.metrics.similarity import (
    attribution_variance,
    sign_agreement_ratio,
)


class TestLinalgAndMetrics(unittest.TestCase):
    """Test suite for numerical algorithms and distance/similarity metrics."""

    def test_basic_statistics(self):
        vals = [2.0, 4.0, 4.0, 4.0, 5.0, 5.0, 7.0, 9.0]
        self.assertAlmostEqual(mean(vals), 5.0, places=4)
        self.assertAlmostEqual(variance(vals, ddof=1), 4.5714, places=3)
        self.assertAlmostEqual(std_dev(vals, ddof=1), math.sqrt(4.5714), places=3)

    def test_vector_operations(self):
        u = [1.0, 2.0, 3.0]
        v = [4.0, 5.0, 6.0]
        self.assertAlmostEqual(dot_product(u, v), 32.0, places=4)
        self.assertAlmostEqual(euclidean_norm(u), math.sqrt(14.0), places=4)
        self.assertAlmostEqual(euclidean_distance(u, v), math.sqrt(27.0), places=4)
        # Cosine similarity: 32 / (sqrt(14) * sqrt(77)) = 32 / sqrt(1078) ~ 0.97463
        self.assertAlmostEqual(cosine_similarity(u, v), 0.97463, places=4)

    def test_rank_data_with_ties(self):
        vals = [10.0, 20.0, 20.0, 30.0]
        ranks = rank_data(vals)
        # 10.0 -> rank 1.0, tied 20.0 -> average of (2+3)/2 = 2.5, 30.0 -> rank 4.0
        self.assertEqual(ranks, [1.0, 2.5, 2.5, 4.0])

    def test_spearman_and_pearson_correlation(self):
        x = [1.0, 2.0, 3.0, 4.0, 5.0]
        y = [2.0, 4.0, 6.0, 8.0, 10.0]
        self.assertAlmostEqual(pearson_correlation(x, y), 1.0, places=5)
        self.assertAlmostEqual(spearman_rank_correlation(x, y), 1.0, places=5)

        # Monotonic non-linear relationship
        z = [1.0, 8.0, 27.0, 64.0, 125.0]
        self.assertAlmostEqual(spearman_rank_correlation(x, z), 1.0, places=5)

        # Inverse relationship
        inv_y = [10.0, 8.0, 6.0, 4.0, 2.0]
        self.assertAlmostEqual(spearman_rank_correlation(x, inv_y), -1.0, places=5)

    def test_sign_agreement_ratio(self):
        u = [1.0, -2.0, 3.0, -4.0]
        v = [0.5, -1.0, -0.2, -5.0]
        # Matches at index 0, 1, 3 (3 out of 4)
        self.assertAlmostEqual(sign_agreement_ratio(u, v), 0.75, places=4)

    def test_linear_system_solver(self):
        # 2x + y = 5, x + 3y = 10 -> x=1, y=3
        A = [[2.0, 1.0], [1.0, 3.0]]
        b = [5.0, 10.0]
        sol = solve_linear_system_gaussian(A, b)
        self.assertAlmostEqual(sol[0], 1.0, places=4)
        self.assertAlmostEqual(sol[1], 3.0, places=4)


if __name__ == "__main__":
    unittest.main()
