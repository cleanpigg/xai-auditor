"""Unit tests for boundary conditions, extreme values, and numerical edge cases."""

import unittest
from xai_auditor import Auditor
from xai_auditor.models.builtins import BuiltinLogisticRegression


class TestEdgeCases(unittest.TestCase):
    """Test suite for edge cases, numerical stability, and extreme values."""

    def test_extreme_feature_values(self):
        # Very large numbers and very small numbers
        X = [
            [1e6, -1e6, 0.0],
            [2e6, -2e6, 1.0],
            [1.5e6, -1.5e6, 0.5],
            [0.5e6, -0.5e6, 0.2],
            [3e6, -3e6, 1.2],
        ]
        feature_names = ["large_pos", "large_neg", "normal"]
        model = BuiltinLogisticRegression(weights=[1e-6, -1e-6, 0.5], bias=0.0)

        auditor = Auditor(model=model, X=X, feature_names=feature_names)
        result = auditor.run()

        self.assertIsInstance(result.trust_score, int)
        self.assertGreaterEqual(result.trust_score, 0)
        self.assertLessEqual(result.trust_score, 100)

    def test_single_feature_dataset(self):
        # 1-dimensional feature matrix
        X = [[1.0], [2.0], [3.0], [4.0], [5.0], [6.0]]
        y = [0, 1, 0, 1, 0, 1]
        model = BuiltinLogisticRegression().fit(X, y)

        auditor = Auditor(model=model, X=X, y=y, feature_names=["single_feature"])
        result = auditor.run()

        self.assertEqual(len(result.dimension_results), 6)
        self.assertGreaterEqual(result.trust_score, 0)

    def test_custom_callable_probabilities(self):
        # Prediction function returning exact 0.0 or 1.0 boundary values
        def deterministic_step_fn(X_batch):
            return [1.0 if row[0] > 0.5 else 0.0 for row in X_batch]

        X = [[0.1, 0.2], [0.8, 0.9], [0.3, 0.4], [0.9, 0.1], [0.2, 0.7]]
        auditor = Auditor(model=deterministic_step_fn, X=X)
        result = auditor.run()

        self.assertIsInstance(result.trust_score, int)


if __name__ == "__main__":
    unittest.main()
