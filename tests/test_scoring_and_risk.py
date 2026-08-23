"""Unit tests for scoring calculations, weights, and risk classifications."""

import unittest
from xai_auditor.core.types import (
    ApprovalStatus,
    AuditDimension,
    DIMENSION_WEIGHTS,
    RiskTier,
)
from xai_auditor.scoring.risk_classifier import classify_risk
from xai_auditor.scoring.trust_score import calculate_trust_score


class TestScoringAndRisk(unittest.TestCase):
    """Test suite for trust scoring and regulatory risk classification."""

    def test_dimension_weights_sum_to_one(self):
        total_weight = sum(DIMENSION_WEIGHTS.values())
        self.assertAlmostEqual(total_weight, 1.0, places=5)
        self.assertEqual(DIMENSION_WEIGHTS[AuditDimension.FIDELITY], 0.25)
        self.assertEqual(DIMENSION_WEIGHTS[AuditDimension.STABILITY], 0.20)
        self.assertEqual(DIMENSION_WEIGHTS[AuditDimension.CONSISTENCY], 0.15)
        self.assertEqual(DIMENSION_WEIGHTS[AuditDimension.MANIPULATION], 0.15)
        self.assertEqual(DIMENSION_WEIGHTS[AuditDimension.DRIFT], 0.15)
        self.assertEqual(DIMENSION_WEIGHTS[AuditDimension.COVERAGE], 0.10)

    def test_trust_score_calculation(self):
        # All dimensions perfect score 100 -> Trust score 100
        scores = {dim: 100 for dim in AuditDimension}
        self.assertEqual(calculate_trust_score(scores), 100)

        # All dimensions score 0 -> Trust score 0
        zero_scores = {dim: 0 for dim in AuditDimension}
        self.assertEqual(calculate_trust_score(zero_scores), 0)

        # Mixed scores test:
        # Fidelity: 80 * 0.25 = 20
        # Stability: 90 * 0.20 = 18
        # Consistency: 70 * 0.15 = 10.5
        # Manipulation: 80 * 0.15 = 12
        # Drift: 90 * 0.15 = 13.5
        # Coverage: 100 * 0.10 = 10
        # Total = 20 + 18 + 10.5 + 12 + 13.5 + 10 = 84
        test_scores = {
            AuditDimension.FIDELITY: 80,
            AuditDimension.STABILITY: 90,
            AuditDimension.CONSISTENCY: 70,
            AuditDimension.MANIPULATION: 80,
            AuditDimension.DRIFT: 90,
            AuditDimension.COVERAGE: 100,
        }
        self.assertEqual(calculate_trust_score(test_scores), 84)

    def test_risk_classification_thresholds(self):
        # Low risk: 85 - 100
        tier, status = classify_risk(85)
        self.assertEqual(tier, RiskTier.LOW_RISK)
        self.assertEqual(status, ApprovalStatus.APPROVED_UNCONDITIONAL)

        # Medium risk: 75 - 84
        tier, status = classify_risk(84)
        self.assertEqual(tier, RiskTier.MEDIUM_RISK)
        self.assertEqual(status, ApprovalStatus.APPROVED_STANDARD_TELEMETRY)

        tier, status = classify_risk(75)
        self.assertEqual(tier, RiskTier.MEDIUM_RISK)

        # High risk: 60 - 74
        tier, status = classify_risk(74)
        self.assertEqual(tier, RiskTier.HIGH_RISK)
        self.assertEqual(status, ApprovalStatus.CONDITIONAL_APPROVAL)

        tier, status = classify_risk(60)
        self.assertEqual(tier, RiskTier.HIGH_RISK)

        # Critical risk: < 60
        tier, status = classify_risk(59)
        self.assertEqual(tier, RiskTier.CRITICAL_RISK)
        self.assertEqual(status, ApprovalStatus.REJECTED_REAUDIT_REQUIRED)


if __name__ == "__main__":
    unittest.main()
