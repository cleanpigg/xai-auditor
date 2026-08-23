"""Unit tests for the six individual explainability audit dimensions."""

import unittest
from xai_auditor.auditors.consistency import ConsistencyAuditor
from xai_auditor.auditors.coverage import CoverageAuditor
from xai_auditor.auditors.drift import DriftAuditor
from xai_auditor.auditors.fidelity import FidelityAuditor
from xai_auditor.auditors.manipulation import ManipulationAuditor
from xai_auditor.auditors.stability import StabilityAuditor
from xai_auditor.core.types import AuditDimension
from xai_auditor.models.builtins import BuiltinLogisticRegression


class TestAuditDimensions(unittest.TestCase):
    """Test suite for the six audit dimensions."""

    def setUp(self):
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

    def test_stability_auditor(self):
        auditor = StabilityAuditor(epsilon=0.02, n_samples=6)
        res = auditor.audit(model=self.model, X=self.X, feature_names=self.feature_names)

        self.assertEqual(res.dimension, AuditDimension.STABILITY)
        self.assertGreaterEqual(res.score, 20)
        self.assertLessEqual(res.score, 99)
        self.assertIn("spearman_rank_correlation", res.metrics)
        self.assertIn("local_consistency", res.metrics)
        self.assertTrue(len(res.findings) > 0)

    def test_fidelity_auditor(self):
        auditor = FidelityAuditor(n_samples=6, max_ablation_steps=4)
        res = auditor.audit(model=self.model, X=self.X, feature_names=self.feature_names)

        self.assertEqual(res.dimension, AuditDimension.FIDELITY)
        self.assertGreaterEqual(res.score, 45)
        self.assertLessEqual(res.score, 95)
        self.assertIn("roar_effectiveness", res.metrics)
        self.assertIn("kar_recovery_rate", res.metrics)

    def test_consistency_auditor(self):
        auditor = ConsistencyAuditor(top_k=2, rbo_p=0.9, n_samples=6)
        res = auditor.audit(model=self.model, X=self.X, feature_names=self.feature_names)

        self.assertEqual(res.dimension, AuditDimension.CONSISTENCY)
        self.assertGreaterEqual(res.score, 30)
        self.assertLessEqual(res.score, 95)
        self.assertIn("top_k_jaccard", res.metrics)
        self.assertIn("sign_agreement", res.metrics)
        self.assertIn("rank_biased_overlap", res.metrics)

    def test_manipulation_auditor(self):
        auditor = ManipulationAuditor(n_samples=5)
        res = auditor.audit(model=self.model, X=self.X, feature_names=self.feature_names)

        self.assertEqual(res.dimension, AuditDimension.MANIPULATION)
        self.assertGreaterEqual(res.score, 30)
        self.assertLessEqual(res.score, 95)
        self.assertIn("explanation_manipulation_index", res.metrics)

    def test_drift_auditor(self):
        auditor = DriftAuditor(split_ratio=0.5, n_samples_per_window=4)
        res = auditor.audit(model=self.model, X=self.X, feature_names=self.feature_names)

        self.assertEqual(res.dimension, AuditDimension.DRIFT)
        self.assertGreaterEqual(res.score, 35)
        self.assertLessEqual(res.score, 98)
        self.assertIn("max_feature_psi", res.metrics)

    def test_coverage_auditor(self):
        auditor = CoverageAuditor(batch_size=5)
        res = auditor.audit(model=self.model, X=self.X, feature_names=self.feature_names)

        self.assertEqual(res.dimension, AuditDimension.COVERAGE)
        self.assertGreaterEqual(res.score, 0)
        self.assertLessEqual(res.score, 99)
        self.assertIn("success_rate", res.metrics)
        self.assertIn("latency_p95_ms", res.metrics)


if __name__ == "__main__":
    unittest.main()
