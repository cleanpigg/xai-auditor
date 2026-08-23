"""Unit tests for the top-level Auditor public API, serialization, and reporting."""

import json
import os
import tempfile
import unittest
from xai_auditor import Auditor
from xai_auditor.core.types import AuditDimension, RiskTier
from xai_auditor.models.builtins import BuiltinLogisticRegression


class TestPublicAPI(unittest.TestCase):
    """Test suite for high-level Auditor API, JSON serialization, and HTML reports."""

    def setUp(self):
        self.X = [
            [0.5, 1.2, 0.1, 0.9],
            [0.2, 0.3, 0.8, 0.1],
            [0.9, 1.5, 0.2, 0.8],
            [0.1, 0.2, 0.9, 0.3],
            [0.7, 0.9, 0.3, 0.7],
            [0.3, 0.4, 0.7, 0.2],
        ]
        self.y = [1, 0, 1, 0, 1, 0]
        self.feature_names = ["income_ratio", "credit_score", "debt_burden", "loan_amount"]
        self.model = BuiltinLogisticRegression(weights=[0.8, -0.4, 0.9, -0.6], bias=0.2)

    def test_auditor_full_run(self):
        auditor = Auditor(
            model=self.model,
            X=self.X,
            y=self.y,
            feature_names=self.feature_names,
            dataset_name="Test Underwriting v1",
        )
        result = auditor.run()

        self.assertIsInstance(result.trust_score, int)
        self.assertGreaterEqual(result.trust_score, 0)
        self.assertLessEqual(result.trust_score, 100)
        self.assertIsInstance(result.risk_tier, RiskTier)
        self.assertEqual(len(result.dimension_results), 6)

        # Test summary generation
        summary = result.summary()
        self.assertIn("EXPLAINABILITY TRUST SCORE", summary)
        self.assertIn(result.risk_tier.value.upper(), summary)

    def test_serialization_to_dict_and_json(self):
        auditor = Auditor(model=self.model, X=self.X, y=self.y, feature_names=self.feature_names)
        result = auditor.run()

        res_dict = result.to_dict()
        self.assertIn("trust_score", res_dict)
        self.assertIn("dimensions", res_dict)
        self.assertIn("findings", res_dict)

        json_str = result.to_json()
        parsed = json.loads(json_str)
        self.assertEqual(parsed["trust_score"], result.trust_score)

    def test_html_report_saving(self):
        auditor = Auditor(model=self.model, X=self.X, y=self.y, feature_names=self.feature_names)
        result = auditor.run()

        with tempfile.NamedTemporaryFile(suffix=".html", delete=False) as tmp:
            tmp_path = tmp.name

        try:
            result.save_html_report(tmp_path)
            self.assertTrue(os.path.exists(tmp_path))
            with open(tmp_path, "r", encoding="utf-8") as f:
                content = f.read()
                self.assertIn("<!DOCTYPE html>", content)
                self.assertIn("EXPLAINABILITY AUDIT ASSURANCE CERTIFICATE", content)
        finally:
            if os.path.exists(tmp_path):
                os.remove(tmp_path)

    def test_audit_single_dimension(self):
        auditor = Auditor(model=self.model, X=self.X, feature_names=self.feature_names)
        dim_res = auditor.audit_dimension(AuditDimension.CONSISTENCY)

        self.assertEqual(dim_res.dimension, AuditDimension.CONSISTENCY)
        self.assertIn("top_k_jaccard", dim_res.metrics)
        self.assertIn("rank_biased_overlap", dim_res.metrics)


if __name__ == "__main__":
    unittest.main()
