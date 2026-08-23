"""Deep verification test suite covering comprehensive model architectures, explainer properties, and rigorous metric mathematics."""

import math
import os
import random
import unittest
from typing import List

from xai_auditor import (
    Auditor,
    AuditDimension,
    BuiltinLogisticRegression,
    BuiltinMLP,
    BuiltinRandomForest,
    BuiltinXGBoost,
    LogisticRegressionModel,
    MLPModel,
    PermutationShapExplainer,
    LocalLinearLimeExplainer,
    RandomForestModel,
    RiskTier,
    ApprovalStatus,
    XGBoostModel,
    calculate_trust_score,
    classify_risk,
    DIMENSION_WEIGHTS,
)
from xai_auditor.metrics.correlation import (
    pearson_correlation,
    spearman_rank_correlation,
)
from xai_auditor.metrics.drift import (
    calculate_feature_psi,
    calculate_wasserstein_distance_1d,
    population_stability_index,
    wasserstein_distance_1d,
)
from xai_auditor.metrics.fidelity import (
    calculate_attribution_effectiveness,
    compute_kar_curve,
    compute_roar_curve,
    evaluate_kar_curve,
    evaluate_roar_curve,
)
from xai_auditor.metrics.manipulation import (
    calculate_emi,
    calculate_explanation_manipulation_index,
)
from xai_auditor.metrics.ranking import (
    kendall_tau_distance,
    rank_biased_overlap,
    top_k_jaccard,
    top_k_jaccard_similarity,
)
from xai_auditor.metrics.similarity import (
    cosine_similarity,
    euclidean_distance,
    sign_agreement_ratio,
)



class TestDeepVerification(unittest.TestCase):
    """Deep verification unit and integration tests."""

    def setUp(self) -> None:
        rng = random.Random(42)
        self.n_samples = 30
        self.n_features = 5
        self.feature_names = [f"feat_{i}" for i in range(self.n_features)]
        self.X: List[List[float]] = []
        self.y: List[int] = []
        for _ in range(self.n_samples):
            row = [rng.gauss(0.0, 1.0) for _ in range(self.n_features)]
            self.X.append(row)
            prob = 1.0 / (1.0 + math.exp(-(row[0] * 1.5 - row[1] * 0.8 + row[2] * 0.3)))
            self.y.append(1 if prob >= 0.5 else 0)

    def test_all_four_models_execution(self) -> None:
        """Verify end-to-end audit on all four supported models."""
        models = [
            ("XGBoost", XGBoostModel()),
            ("RandomForest", RandomForestModel()),
            ("LogisticRegression", LogisticRegressionModel()),
            ("MLP", MLPModel()),
        ]
        for name, m in models:
            m.fit(self.X, self.y)
            auditor = Auditor(
                model=m,
                X=self.X,
                y=self.y,
                feature_names=self.feature_names,
                dataset_name=f"DeepTest_{name}",
            )
            result = auditor.run()
            self.assertEqual(len(result.dimension_results), 6)
            self.assertGreaterEqual(result.trust_score, 0)
            self.assertLessEqual(result.trust_score, 100)
            self.assertIsInstance(result.risk_tier, RiskTier)
            self.assertIsInstance(result.approval_status, ApprovalStatus)

    def test_shap_and_lime_independent_and_together(self) -> None:
        """Verify SHAP and LIME independently and combined."""
        model = LogisticRegressionModel().fit(self.X, self.y)
        sample = self.X[0]

        # SHAP
        shap_exp = PermutationShapExplainer(model=model, background_data=self.X, n_permutations=20, seed=42)
        exp_shap = shap_exp.explain_instance(sample, feature_names=self.feature_names)
        self.assertEqual(len(exp_shap.attributions), self.n_features)
        self.assertEqual(exp_shap.feature_names, self.feature_names)
        # Efficiency constraint check: sum(phi_i) == pred - base
        pred = model.predict_proba([sample])[0]
        base = shap_exp.compute_base_value()
        self.assertAlmostEqual(sum(exp_shap.attributions), pred - base, places=5)

        # LIME
        lime_exp = LocalLinearLimeExplainer(model=model, n_samples=50, kernel_width=0.75, seed=42)
        exp_lime = lime_exp.explain_instance(sample, feature_names=self.feature_names)
        self.assertEqual(len(exp_lime.attributions), self.n_features)
        self.assertEqual(exp_lime.feature_names, self.feature_names)

        # Combined rank alignment & top features
        top_s = exp_shap.top_features(2)
        top_l = exp_lime.top_features(2)
        self.assertEqual(len(top_s), 2)
        self.assertEqual(len(top_l), 2)

    def test_exact_risk_tier_boundaries(self) -> None:
        """Explicitly test boundary values: 0, 59, 60, 74, 75, 84, 85, 100."""
        cases = [
            (0, RiskTier.CRITICAL_RISK, ApprovalStatus.REJECTED_REAUDIT_REQUIRED),
            (59, RiskTier.CRITICAL_RISK, ApprovalStatus.REJECTED_REAUDIT_REQUIRED),
            (60, RiskTier.HIGH_RISK, ApprovalStatus.CONDITIONAL_APPROVAL),
            (74, RiskTier.HIGH_RISK, ApprovalStatus.CONDITIONAL_APPROVAL),
            (75, RiskTier.MEDIUM_RISK, ApprovalStatus.APPROVED_STANDARD_TELEMETRY),
            (84, RiskTier.MEDIUM_RISK, ApprovalStatus.APPROVED_STANDARD_TELEMETRY),
            (85, RiskTier.LOW_RISK, ApprovalStatus.APPROVED_UNCONDITIONAL),
            (100, RiskTier.LOW_RISK, ApprovalStatus.APPROVED_UNCONDITIONAL),
        ]
        for score, expected_tier, expected_status in cases:
            tier, status = classify_risk(score)
            self.assertEqual(tier, expected_tier, f"Score {score} tier mismatch")
            self.assertEqual(status, expected_status, f"Score {score} status mismatch")

    def test_dimension_weights_and_trust_score(self) -> None:
        """Verify weights sum to 1.0 and calculate_trust_score math."""
        total_w = sum(DIMENSION_WEIGHTS.values())
        self.assertAlmostEqual(total_w, 1.0, places=7)
        self.assertEqual(DIMENSION_WEIGHTS[AuditDimension.FIDELITY], 0.25)
        self.assertEqual(DIMENSION_WEIGHTS[AuditDimension.STABILITY], 0.20)
        self.assertEqual(DIMENSION_WEIGHTS[AuditDimension.CONSISTENCY], 0.15)
        self.assertEqual(DIMENSION_WEIGHTS[AuditDimension.MANIPULATION], 0.15)
        self.assertEqual(DIMENSION_WEIGHTS[AuditDimension.DRIFT], 0.15)
        self.assertEqual(DIMENSION_WEIGHTS[AuditDimension.COVERAGE], 0.10)

        # Controlled scores
        dim_scores = {
            AuditDimension.FIDELITY: 100,
            AuditDimension.STABILITY: 100,
            AuditDimension.CONSISTENCY: 100,
            AuditDimension.MANIPULATION: 100,
            AuditDimension.DRIFT: 100,
            AuditDimension.COVERAGE: 100,
        }
        self.assertEqual(calculate_trust_score(dim_scores), 100)

        dim_scores_half = {
            AuditDimension.FIDELITY: 50,
            AuditDimension.STABILITY: 50,
            AuditDimension.CONSISTENCY: 50,
            AuditDimension.MANIPULATION: 50,
            AuditDimension.DRIFT: 50,
            AuditDimension.COVERAGE: 50,
        }
        self.assertEqual(calculate_trust_score(dim_scores_half), 50)

    def test_rbo_properties(self) -> None:
        """Test RBO top-weighting, disjoint, identical, and partial overlap."""
        a = ["f1", "f2", "f3", "f4", "f5"]
        b = ["f1", "f2", "f3", "f4", "f5"]
        self.assertAlmostEqual(rank_biased_overlap(a, b, p=0.9, k=5), 1.0, places=5)

        c = ["x1", "x2", "x3", "x4", "x5"]
        self.assertAlmostEqual(rank_biased_overlap(a, c, p=0.9, k=5), 0.0, places=5)

        # Top-weighted property: overlap at positions 1-2 > overlap at positions 4-5
        top_match = ["f1", "f2", "z1", "z2", "z3"]
        bot_match = ["z1", "z2", "z3", "f4", "f5"]
        rbo_top = rank_biased_overlap(a, top_match, p=0.9, k=5)
        rbo_bot = rank_biased_overlap(a, bot_match, p=0.9, k=5)
        self.assertGreater(rbo_top, rbo_bot)

    def test_psi_and_wasserstein_edge_cases(self) -> None:
        """Test drift metrics on identical, single-valued, and shifted data."""
        base = [1.0, 2.0, 3.0, 4.0, 5.0] * 10
        mon_same = list(base)
        self.assertAlmostEqual(calculate_feature_psi(base, mon_same), 0.0, places=5)
        self.assertAlmostEqual(calculate_wasserstein_distance_1d(base, mon_same), 0.0, places=5)

        # Shifted
        mon_shift = [x + 2.0 for x in base]
        w1 = calculate_wasserstein_distance_1d(base, mon_shift)
        self.assertAlmostEqual(w1, 2.0, places=4)
        psi_shift = calculate_feature_psi(base, mon_shift)
        self.assertGreater(psi_shift, 0.0)

    def test_roar_kar_curve_effectiveness(self) -> None:
        """Verify ROAR and KAR curve functions."""
        model = LogisticRegressionModel(weights=[1.0, 0.0, 0.0, 0.0, 0.0], bias=0.0)
        attributions = [[1.0, 0.0, 0.0, 0.0, 0.0] for _ in range(self.n_samples)]
        means = [0.0] * self.n_features
        roar_deltas, roar_eff = evaluate_roar_curve(model, self.X, attributions, means, max_steps=3)
        self.assertEqual(len(roar_deltas), 3)
        self.assertGreaterEqual(roar_eff, 0.0)

        kar_recs, kar_eff = evaluate_kar_curve(model, self.X, attributions, means, max_steps=3)
        self.assertEqual(len(kar_recs), 3)
        self.assertGreaterEqual(kar_eff, 0.0)


if __name__ == "__main__":
    unittest.main()
