"""Regression test suite for confirmed bug fixes and protected governance properties."""

import math
import random
import unittest
from typing import List

from xai_auditor import (
    Auditor,
    AuditDimension,
    BuiltinLogisticRegression,
    DIMENSION_WEIGHTS,
    PermutationShapExplainer,
    RiskTier,
    ApprovalStatus,
    calculate_trust_score,
    classify_risk,
    UniversalModelAdapter,
)
from xai_auditor.auditors.drift import DriftAuditor
from xai_auditor.auditors.stability import StabilityAuditor
from xai_auditor.auditors.consistency import ConsistencyAuditor
from xai_auditor.scoring.dimension_scores import score_consistency


class TestRegressionsAndGovernance(unittest.TestCase):
    """Test suite covering bug fixes, mathematical invariants, and governance behavior."""

    def setUp(self) -> None:
        self.X = [
            [0.8, 1.2, 0.4, 0.9],
            [0.2, 0.4, 0.1, 0.2],
            [0.7, 1.0, 0.6, 0.8],
            [0.1, 0.3, 0.0, 0.1],
            [0.9, 1.5, 0.8, 1.0],
            [0.3, 0.5, 0.2, 0.3],
            [0.6, 0.8, 0.5, 0.7],
            [0.2, 0.2, 0.1, 0.2],
        ]
        self.y = [1, 0, 1, 0, 1, 0, 1, 0]
        self.feature_names = ["feat1", "feat2", "feat3", "feat4"]
        self.model = BuiltinLogisticRegression(weights=[1.0, -0.5, 1.2, -0.8], bias=0.1)

    def test_universal_model_adapter_model_name_setter_regression(self) -> None:
        """Bug 1 Regression: Verify UniversalModelAdapter supports model_name setter and Auditor assignment."""
        raw_callable = lambda data: [0.5] * len(data)
        adapter = UniversalModelAdapter(model=raw_callable, model_name="InitialName")
        self.assertEqual(adapter.model_name, "InitialName")

        # Verify setter works directly
        adapter.model_name = "NewDirectName"
        self.assertEqual(adapter.model_name, "NewDirectName")

        # Verify Auditor init with pre-instantiated adapter and explicit model_name does not raise AttributeError
        auditor = Auditor(
            model=adapter,
            X=self.X,
            y=self.y,
            feature_names=self.feature_names,
            model_name="TestAdapter",
        )
        self.assertEqual(auditor.model.model_name, "TestAdapter")

    def test_auditor_seed_propagation_to_drift_auditor_regression(self) -> None:
        """Bug 2 Regression: Verify Auditor propagates top-level seed to DriftAuditor unless overridden."""
        # 1. Top-level seed propagation
        auditor_seeded = Auditor(
            model=self.model,
            X=self.X,
            y=self.y,
            feature_names=self.feature_names,
            seed=123,
        )
        # Check runner's drift auditor seed
        drift_auditor = auditor_seeded.runner.auditors.get(AuditDimension.DRIFT)
        self.assertIsNotNone(drift_auditor)
        self.assertEqual(drift_auditor.seed, 123)

        # 2. Explicit drift_kwargs seed overrides top-level seed
        auditor_override = Auditor(
            model=self.model,
            X=self.X,
            y=self.y,
            feature_names=self.feature_names,
            seed=123,
            drift_kwargs={"seed": 999},
        )
        drift_auditor_override = auditor_override.runner.auditors.get(AuditDimension.DRIFT)
        self.assertIsNotNone(drift_auditor_override)
        self.assertEqual(drift_auditor_override.seed, 999)

    def test_shap_efficiency_and_additivity(self) -> None:
        """Verify SHAP additivity / efficiency invariant: sum(attributions) == f(x) - E[f(x)]."""
        explainer = PermutationShapExplainer(
            model=self.model,
            background_data=self.X,
            n_permutations=30,
            seed=42,
        )
        base_val = explainer.compute_base_value()

        for row in self.X[:5]:
            pred = self.model.predict_proba([row])[0]
            exp = explainer.explain_instance(row, feature_names=self.feature_names)
            attribution_sum = sum(exp.attributions)
            expected_delta = pred - base_val
            # Must satisfy efficiency up to machine precision
            self.assertAlmostEqual(attribution_sum, expected_delta, places=6)

    def test_stability_auditor_behavior(self) -> None:
        """Verify Stability dimension execution and metric invariance."""
        auditor = StabilityAuditor(epsilon=0.01, n_samples=6, seed=42)
        res = auditor.audit(model=self.model, X=self.X, feature_names=self.feature_names)
        self.assertEqual(res.dimension, AuditDimension.STABILITY)
        self.assertIn("spearman_rank_correlation", res.metrics)
        self.assertIn("local_consistency", res.metrics)
        self.assertGreaterEqual(res.score, 20)
        self.assertLessEqual(res.score, 99)

    def test_consistency_scoring_formula(self) -> None:
        """Verify Consistency dimension score formula follows documented weighting."""
        # J_k * 35 + Sign_agr * 30 + Cos * 20 + RBO * 15 (bounded in [30, 95])
        # Case 1: Perfect agreement (35 + 30 + 20 + 15 = 100 -> clipped to 95)
        score_perfect = score_consistency(top_k_jaccard=1.0, sign_agreement=1.0, cosine_sim=1.0, rbo=1.0)
        self.assertEqual(score_perfect, 95)

        # Case 2: Zero agreement (0 -> clipped to 30)
        score_zero = score_consistency(top_k_jaccard=0.0, sign_agreement=0.0, cosine_sim=0.0, rbo=0.0)
        self.assertEqual(score_zero, 30)

        # Case 3: 50% across all metrics -> 0.5 * 100 = 50 -> 50 (bounded in [30, 95])
        score_mid = score_consistency(top_k_jaccard=0.5, sign_agreement=0.5, cosine_sim=0.5, rbo=0.5)
        self.assertEqual(score_mid, 50)

    def test_governance_risk_classification_and_weights(self) -> None:
        """Verify regulatory risk thresholds and weights are preserved."""
        self.assertEqual(classify_risk(85)[0], RiskTier.LOW_RISK)
        self.assertEqual(classify_risk(84)[0], RiskTier.MEDIUM_RISK)
        self.assertEqual(classify_risk(75)[0], RiskTier.MEDIUM_RISK)
        self.assertEqual(classify_risk(74)[0], RiskTier.HIGH_RISK)
        self.assertEqual(classify_risk(60)[0], RiskTier.HIGH_RISK)
        self.assertEqual(classify_risk(59)[0], RiskTier.CRITICAL_RISK)

        weights = DIMENSION_WEIGHTS
        self.assertEqual(weights[AuditDimension.FIDELITY], 0.25)
        self.assertEqual(weights[AuditDimension.STABILITY], 0.20)
        self.assertEqual(weights[AuditDimension.CONSISTENCY], 0.15)
        self.assertEqual(weights[AuditDimension.MANIPULATION], 0.15)
        self.assertEqual(weights[AuditDimension.DRIFT], 0.15)
        self.assertEqual(weights[AuditDimension.COVERAGE], 0.10)
        self.assertAlmostEqual(sum(weights.values()), 1.0, places=7)

    def test_drift_auditor_controlled_discrimination(self) -> None:
        """Verify DriftAuditor discriminative validity with sufficient window size."""
        # Generate synthetic population
        rng = random.Random(42)
        n = 200
        p = 4
        X_base = [[rng.gauss(0.0, 1.0) for _ in range(p)] for _ in range(n)]
        X_mon_iid = [[rng.gauss(0.0, 1.0) for _ in range(p)] for _ in range(n)]
        # Shift first two features mildly
        X_mon_mild = [[row[0] + 0.5, row[1] - 0.5, row[2], row[3]] for row in X_mon_iid]
        # Shift first two features strongly
        X_mon_strong = [[row[0] + 3.0, row[1] - 3.0, row[2], row[3]] for row in X_mon_iid]

        # Use sufficient window size (n_samples_per_window=100)
        auditor = DriftAuditor(n_samples_per_window=100, seed=42)
        res_iid = auditor.audit(self.model, X_base, X_monitoring=X_mon_iid, feature_names=self.feature_names)
        res_mild = auditor.audit(self.model, X_base, X_monitoring=X_mon_mild, feature_names=self.feature_names)
        res_strong = auditor.audit(self.model, X_base, X_monitoring=X_mon_strong, feature_names=self.feature_names)

        # Verify Wasserstein distance monotonically increases with shift
        wass_iid = res_iid.metrics["mean_wasserstein_distance"]
        wass_mild = res_mild.metrics["mean_wasserstein_distance"]
        wass_strong = res_strong.metrics["mean_wasserstein_distance"]
        self.assertLess(wass_iid, wass_mild)
        self.assertLess(wass_mild, wass_strong)

        # Verify score ordering: No Drift >= Mild Drift >= Strong Drift
        self.assertGreaterEqual(res_iid.score, res_mild.score)
        self.assertGreaterEqual(res_mild.score, res_strong.score)


if __name__ == "__main__":
    unittest.main()
