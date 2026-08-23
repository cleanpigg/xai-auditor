"""Unit tests for SHAP and LIME surrogate explainers."""

import unittest
from xai_auditor.core.types import ExplainerFamily
from xai_auditor.explainers.lime_explainer import LocalLinearLimeExplainer
from xai_auditor.explainers.shap_explainer import PermutationShapExplainer
from xai_auditor.models.builtins import BuiltinLogisticRegression


class TestExplainers(unittest.TestCase):
    """Test suite for explanation engines and efficiency constraints."""

    def setUp(self):
        self.weights = [1.5, -1.0, 0.5]
        self.bias = 0.2
        self.model = BuiltinLogisticRegression(weights=self.weights, bias=self.bias)
        self.feature_names = ["feat_pos", "feat_neg", "feat_small"]
        self.background = [
            [0.0, 0.0, 0.0],
            [1.0, 1.0, 1.0],
            [0.5, 0.5, 0.5],
        ]

    def test_permutation_shap_efficiency_constraint(self):
        explainer = PermutationShapExplainer(
            model=self.model,
            background_data=self.background,
            n_permutations=20,
            seed=42,
        )
        instance = [1.0, 0.2, 0.8]
        exp = explainer.explain_instance(instance, feature_names=self.feature_names)

        # Efficiency constraint check: sum(phi_j) == f(x) - E[f(z)]
        pred = self.model.predict_proba([instance])[0]
        base_val = explainer.compute_base_value()
        expected_diff = pred - base_val
        actual_sum = sum(exp.attributions)

        self.assertAlmostEqual(actual_sum, expected_diff, places=4)
        self.assertEqual(exp.explainer_family, ExplainerFamily.SHAP)
        self.assertEqual(len(exp.attributions), 3)

    def test_shap_top_k_indices_and_names(self):
        explainer = PermutationShapExplainer(
            model=self.model,
            background_data=self.background,
            n_permutations=20,
            seed=42,
        )
        instance = [2.0, -2.0, 0.1]
        exp = explainer.explain_instance(instance, feature_names=self.feature_names)

        top_k = exp.get_top_k_features(k=2)
        self.assertEqual(len(top_k), 2)

    def test_lime_linear_surrogate(self):
        explainer = LocalLinearLimeExplainer(
            model=self.model,
            feature_stds=[1.0, 1.0, 1.0],
            n_samples=30,
            kernel_width=0.75,
            seed=42,
        )
        instance = [1.0, 0.5, 0.2]
        exp = explainer.explain_instance(instance, feature_names=self.feature_names)

        self.assertEqual(exp.explainer_family, ExplainerFamily.LIME)
        self.assertEqual(len(exp.attributions), 3)
        # Verify attribution for positive weight is positive
        self.assertGreater(exp.attributions[0], 0.0)


if __name__ == "__main__":
    unittest.main()
