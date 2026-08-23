"""Comprehensive test suite for DriftAuditor v0.2.0 redesign.

Covers:
1. Quantile binning accuracy and distribution separation
2. Equal-width binning backward compatibility
3. Duplicate quantile boundary / tie handling
4. Constant feature / zero-variance handling
5. Small sample size dynamic window scaling
6. Standardized Wasserstein scale invariance and normalization
7. Hybrid scoring calibration and risk tier mapping
8. IID distribution robustness (no false positive drift)
9. Heavy-tail and outlier resistance
10. Full end-to-end DriftAuditor and Auditor integration
"""

import math
import random
import unittest
from typing import List

from xai_auditor import (
    Auditor,
    AuditDimension,
    BuiltinLogisticRegression,
    RiskTier,
)
from xai_auditor.auditors.drift import DriftAuditor
from xai_auditor.metrics.drift import (
    calculate_feature_psi,
    calculate_standardized_wasserstein,
    calculate_wasserstein_distance_1d,
)
from xai_auditor.scoring.dimension_scores import score_drift


class TestDriftAuditorV2Redesign(unittest.TestCase):
    """Test suite for DriftAuditor v0.2.0 methodology and metrics."""

    def setUp(self) -> None:
        self.rng = random.Random(42)
        self.n_samples = 200
        self.n_features = 4
        self.feature_names = ["f1", "f2", "f3", "f4"]
        self.weights = [1.5, -1.0, 0.8, -0.5]
        self.model = BuiltinLogisticRegression(weights=self.weights, bias=0.0)

    def test_1_quantile_binning_accuracy(self) -> None:
        """1. Quantile binning accurately measures distributional divergence."""
        base = [self.rng.gauss(0.0, 1.0) for _ in range(100)]
        mon_iid = [self.rng.gauss(0.0, 1.0) for _ in range(100)]
        mon_shifted = [self.rng.gauss(1.0, 1.0) for _ in range(100)]

        psi_iid = calculate_feature_psi(base, mon_iid, n_bins=4, bin_strategy="quantile")
        psi_shift = calculate_feature_psi(base, mon_shifted, n_bins=4, bin_strategy="quantile")

        # IID should have very low PSI (< 0.10, stationary)
        self.assertLess(psi_iid, 0.10)
        # Shifted distribution should have significant PSI (> 0.25)
        self.assertGreater(psi_shift, 0.25)
        self.assertLess(psi_iid, psi_shift)

    def test_2_equal_width_backwards_compatibility(self) -> None:
        """2. Equal-width binning strategy is preserved and functional."""
        base = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0]
        mon = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0]
        psi_eq = calculate_feature_psi(base, mon, n_bins=4, bin_strategy="equal_width")
        self.assertAlmostEqual(psi_eq, 0.0, places=5)

        mon_shifted = [x + 10.0 for x in base]
        psi_eq_shift = calculate_feature_psi(base, mon_shifted, n_bins=4, bin_strategy="equal_width")
        self.assertGreater(psi_eq_shift, 0.0)

    def test_3_duplicate_quantile_boundaries(self) -> None:
        """3. Quantile binning gracefully handles repeated values and tied quantiles."""
        # 80% zeros, 20% non-zeros (typical sparse attribution distribution)
        base = [0.0] * 80 + [1.0, 2.0, 3.0, 4.0] * 5
        mon = [0.0] * 80 + [1.0, 2.0, 3.0, 4.0] * 5
        psi = calculate_feature_psi(base, mon, n_bins=4, bin_strategy="quantile")
        self.assertAlmostEqual(psi, 0.0, places=4)

        # Shifted non-zero tail
        mon_diff = [0.0] * 40 + [5.0] * 60
        psi_diff = calculate_feature_psi(base, mon_diff, n_bins=4, bin_strategy="quantile")
        self.assertGreater(psi_diff, 0.0)

    def test_4_constant_feature_handling(self) -> None:
        """4. Constant and zero-variance features do not raise exceptions."""
        base_const = [3.14] * 50
        mon_const = [3.14] * 50
        psi = calculate_feature_psi(base_const, mon_const)
        self.assertEqual(psi, 0.0)

        std_w1 = calculate_standardized_wasserstein(base_const, mon_const)
        self.assertEqual(std_w1, 0.0)

        # Baseline constant, monitoring different constant
        mon_other = [5.0] * 50
        std_w1_diff = calculate_standardized_wasserstein(base_const, mon_other)
        self.assertGreater(std_w1_diff, 0.0)

    def test_5_small_sample_size_scaling(self) -> None:
        """5. DriftAuditor dynamically scales window when data has few samples."""
        X_small = [[0.1, 0.2, 0.3, 0.4], [0.5, 0.6, 0.7, 0.8], [0.9, 0.1, 0.2, 0.3], [0.4, 0.5, 0.6, 0.7]]
        auditor = DriftAuditor(n_samples_per_window=100)
        res = auditor.audit(model=self.model, X=X_small, feature_names=self.feature_names)
        self.assertEqual(res.dimension, AuditDimension.DRIFT)
        self.assertIn("mean_feature_psi", res.metrics)
        self.assertIn("mean_standardized_wasserstein", res.metrics)
        self.assertLessEqual(res.metrics["baseline_samples"], len(X_small))

    def test_6_standardized_wasserstein_scale_invariance(self) -> None:
        """6. Standardized Wasserstein distance is invariant to linear unit rescaling."""
        base = [self.rng.gauss(10.0, 2.0) for _ in range(100)]
        mon = [x + 1.0 for x in base]

        # Scaled by 100x
        scale = 100.0
        base_scaled = [x * scale for x in base]
        mon_scaled = [x * scale for x in mon]

        raw_w1 = calculate_wasserstein_distance_1d(base, mon)
        raw_w1_scaled = calculate_wasserstein_distance_1d(base_scaled, mon_scaled)
        self.assertAlmostEqual(raw_w1 * scale, raw_w1_scaled, places=4)

        std_w1 = calculate_standardized_wasserstein(base, mon)
        std_w1_scaled = calculate_standardized_wasserstein(base_scaled, mon_scaled)
        # Standardized distance should be identical regardless of scale
        self.assertAlmostEqual(std_w1, std_w1_scaled, places=4)

    def test_7_hybrid_scoring_calibration(self) -> None:
        """7. score_drift properly maps stationary, mild, moderate, and strong drift to score ranges."""
        # Stationary / No drift -> [85, 98] (Low Risk)
        score_stationary = score_drift(mean_feature_psi=0.015, mean_standardized_wasserstein=0.10)
        self.assertGreaterEqual(score_stationary, 85)
        self.assertLessEqual(score_stationary, 98)

        # Mild drift -> [75, 84] (Medium Risk)
        score_mild = score_drift(mean_feature_psi=0.12, mean_standardized_wasserstein=0.45)
        self.assertGreaterEqual(score_mild, 75)
        self.assertLessEqual(score_mild, 84)

        # Moderate drift -> [60, 74] (High Risk)
        score_mod = score_drift(mean_feature_psi=0.30, mean_standardized_wasserstein=0.85)
        self.assertGreaterEqual(score_mod, 60)
        self.assertLessEqual(score_mod, 74)

        # Strong / Critical drift -> [35, 59] (Critical Risk)
        score_strong = score_drift(mean_feature_psi=1.5, mean_standardized_wasserstein=2.5)
        self.assertGreaterEqual(score_strong, 35)
        self.assertLessEqual(score_strong, 59)

        # Legacy backward compatibility check
        legacy_score = score_drift(max_feature_psi=0.05)
        self.assertEqual(legacy_score, 85)

    def test_8_iid_robustness(self) -> None:
        """8. Random IID splits consistently yield Low Risk / Pass status."""
        X_base = [[self.rng.gauss(0.0, 1.0) for _ in range(self.n_features)] for _ in range(150)]
        X_mon = [[self.rng.gauss(0.0, 1.0) for _ in range(self.n_features)] for _ in range(150)]

        auditor = DriftAuditor(n_samples_per_window=100, seed=42)
        res = auditor.audit(model=self.model, X=X_base, X_monitoring=X_mon, feature_names=self.feature_names)

        self.assertGreaterEqual(res.score, 85)
        self.assertLess(res.metrics["mean_feature_psi"], 0.10)
        self.assertEqual(res.findings[0].severity, "PASS")

    def test_9_feature_outlier_resistance(self) -> None:
        """9. A single noisy/heavy-tailed feature does not dominate Mean Quantile PSI."""
        base = [[self.rng.gauss(0.0, 1.0) for _ in range(self.n_features)] for _ in range(100)]
        # Add shift to feature 0 only, keep remaining features identical
        mon = [[row[0] + 2.0, row[1], row[2], row[3]] for row in base]

        auditor = DriftAuditor(n_samples_per_window=100, seed=42)
        res = auditor.audit(model=self.model, X=base, X_monitoring=mon, feature_names=self.feature_names)

        # Mean PSI should be much lower than Max PSI
        self.assertLess(res.metrics["mean_feature_psi"], res.metrics["max_feature_psi"])
        self.assertIn("mean_standardized_wasserstein", res.metrics)

    def test_10_end_to_end_auditor_integration(self) -> None:
        """10. Full Auditor integration with v0.2.0 DriftAuditor."""
        X_base = [[self.rng.gauss(0.0, 1.0) for _ in range(self.n_features)] for _ in range(100)]
        y_base = [1 if row[0] > 0 else 0 for row in X_base]

        auditor = Auditor(
            model=self.model,
            X=X_base,
            y=y_base,
            feature_names=self.feature_names,
            dimensions=[AuditDimension.DRIFT],
            drift_kwargs={"n_samples_per_window": 50, "bin_strategy": "quantile"},
        )
        result = auditor.run()

        self.assertIn(AuditDimension.DRIFT, result.dimension_results)
        drift_res = result.dimension_results[AuditDimension.DRIFT]
        self.assertGreaterEqual(drift_res.score, 35)
        self.assertLessEqual(drift_res.score, 98)
        self.assertIn("mean_feature_psi", drift_res.metrics)
        self.assertIn("mean_standardized_wasserstein", drift_res.metrics)
        self.assertIn("feature_std_wassersteins", drift_res.raw_evidence)


if __name__ == "__main__":
    unittest.main()
