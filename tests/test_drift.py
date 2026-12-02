"""Comprehensive unit tests for the Drift Auditor."""

import math
import numpy as np
import pytest
from scipy.spatial.distance import cdist
from scipy.stats import spearmanr, wasserstein_distance

from xai_auditor import (
    AuditReport,
    ExplanationBatch,
    Finding,
    Severity,
    ShapeMismatchError,
    ValidationError,
    audit_drift,
)
from xai_auditor.auditors.consistency import _compute_spearman
from xai_auditor.auditors.drift import _build_reference_bin_edges


def _independent_energy_distance(ref_mat: np.ndarray, comp_mat: np.ndarray) -> float:
    """Independent reference implementation of reference-scaled multivariate Energy Distance."""
    ref_std = np.std(ref_mat, axis=0, ddof=1)
    scale = np.where(ref_std > 1e-12, ref_std, 1.0)
    x = comp_mat / scale
    y = ref_mat / scale
    e_xy = float(np.mean(cdist(x, y, metric="euclidean")))
    e_xx = float(np.mean(cdist(x, x, metric="euclidean")))
    e_yy = float(np.mean(cdist(y, y, metric="euclidean")))
    return float(math.sqrt(max(0.0, 2.0 * e_xy - e_xx - e_yy)))


class TestDriftAuditor:
    """Test suite for audit_drift."""

    def test_identical_distributions_yield_zero_drift(self) -> None:
        """1. Identical reference and comparison distributions give 0.0 drift across all metrics."""
        rng = np.random.default_rng(42)
        vals = rng.normal(loc=0.0, scale=1.5, size=(120, 3))
        fnames = ["f0", "f1", "f2"]

        ref = ExplanationBatch(vals, feature_names=fnames, explainer_name="shap")
        comp = ExplanationBatch(vals.copy(), feature_names=fnames, explainer_name="shap")

        report = audit_drift(ref, comp)

        assert isinstance(report, AuditReport)
        assert report.dimension == "drift"
        assert report.is_assessed is True
        assert report.score is None  # Composite scoring deferred

        assert report.metrics["mean_psi"] == pytest.approx(0.0, abs=1e-12)
        assert report.metrics["max_psi"] == pytest.approx(0.0, abs=1e-12)
        assert report.metrics["mean_wasserstein_1d"] == pytest.approx(0.0, abs=1e-12)
        assert report.metrics["max_wasserstein_1d"] == pytest.approx(0.0, abs=1e-12)
        assert report.metrics["mean_standardized_wasserstein"] == pytest.approx(0.0, abs=1e-12)
        assert report.metrics["max_standardized_wasserstein"] == pytest.approx(0.0, abs=1e-12)
        assert report.metrics["multivariate_energy_distance"] == pytest.approx(0.0, abs=1e-12)
        assert report.metrics["importance_ranking_spearman"] == pytest.approx(1.0)
        assert report.metrics["top_importance_feature_changed"] is False
        assert report.metrics["features_realigned"] is False

        for fname in fnames:
            assert report.metrics["feature_psi"][fname] == pytest.approx(0.0, abs=1e-12)
            assert report.metrics["feature_wasserstein_1d"][fname] == pytest.approx(0.0, abs=1e-12)
            assert report.metrics["feature_standardized_wasserstein"][fname] == pytest.approx(0.0, abs=1e-12)

    def test_clear_mean_and_spread_drift_detected(self) -> None:
        """2. Clear attribution mean shift and spread shift produce large positive drift."""
        rng = np.random.default_rng(123)
        ref_vals = np.column_stack([
            rng.normal(0.0, 1.0, size=200),
            rng.normal(0.0, 1.0, size=200),
        ])
        comp_vals = np.column_stack([
            rng.normal(3.0, 1.0, size=200),   # Mean shift (+3 sigma)
            rng.normal(0.0, 4.0, size=200),   # Spread shift (4x std)
        ])
        fnames = ["mean_shifted", "spread_shifted"]

        ref = ExplanationBatch(ref_vals, feature_names=fnames)
        comp = ExplanationBatch(comp_vals, feature_names=fnames)

        report = audit_drift(ref, comp)

        assert report.is_assessed is True
        assert report.score is None
        assert report.metrics["feature_psi"]["mean_shifted"] > 1.0
        assert report.metrics["feature_psi"]["spread_shifted"] > 0.5
        assert report.metrics["feature_wasserstein_1d"]["mean_shifted"] == pytest.approx(3.0, abs=0.3)
        assert report.metrics["feature_standardized_wasserstein"]["mean_shifted"] == pytest.approx(3.0, abs=0.3)
        assert report.metrics["feature_wasserstein_1d"]["spread_shifted"] > 1.5
        assert report.metrics["multivariate_energy_distance"] > 1.0

    def test_decile_psi_matches_independent_manual_calculation_with_smoothing(self) -> None:
        """3. Independent verification of decile PSI including 1e-4 smoothing for empty bins."""
        # Reference: 100 evenly spaced values 0.0, 1.0, ..., 99.0 -> 10 per decile (10%)
        ref_col = np.arange(100, dtype=np.float64)
        # Comparison: 100 values concentrated in top 2 deciles [80..99] -> bottom 8 bins are 0 (smoothed to 1e-4)
        comp_col = np.repeat(np.arange(80, 100, dtype=np.float64), 5)

        ref = ExplanationBatch(ref_col.reshape(-1, 1), feature_names=["x"])
        comp = ExplanationBatch(comp_col.reshape(-1, 1), feature_names=["x"])

        report = audit_drift(ref, comp, n_bins=10, eps=1e-4)

        # Independent manual calculation using reference interior quantiles
        q_edges = np.quantile(ref_col, np.linspace(0.0, 1.0, 11))
        edges = np.concatenate(([-np.inf], q_edges[1:-1], [np.inf]))
        ref_counts, _ = np.histogram(ref_col, bins=edges)
        comp_counts, _ = np.histogram(comp_col, bins=edges)

        # Verify empty comparison bins actually exist so smoothing is exercised
        assert np.any(comp_counts == 0)

        p_ref_raw = np.maximum(1e-4, ref_counts / 100.0)
        p_comp_raw = np.maximum(1e-4, comp_counts / 100.0)
        assert float(np.sum(p_comp_raw)) > 1.0  # Unnormalized floor increases sum above 1.0
        p_ref = p_ref_raw / float(np.sum(p_ref_raw))
        p_comp = p_comp_raw / float(np.sum(p_comp_raw))
        assert float(np.sum(p_ref)) == pytest.approx(1.0)
        assert float(np.sum(p_comp)) == pytest.approx(1.0)
        expected_psi = float(np.sum((p_comp - p_ref) * np.log(p_comp / p_ref)))

        assert report.metrics["feature_effective_bins"]["x"] == 10
        assert report.metrics["feature_psi"]["x"] == pytest.approx(expected_psi, rel=1e-12, abs=1e-12)
        assert math.isfinite(report.metrics["feature_psi"]["x"])
        assert report.metrics["feature_psi"]["x"] >= 0.0

    def test_wasserstein_and_standardized_wasserstein_match_independent_scipy(self) -> None:
        """4. Exact match with scipy.stats.wasserstein_distance and W_1 / std(ddof=1)."""
        ref_col = np.array([-2.0, -1.0, 0.0, 1.0, 2.0, 3.0, 4.0], dtype=np.float64)
        comp_col = np.array([1.0, 2.5, 3.0, 5.5, 7.0], dtype=np.float64)

        ref = ExplanationBatch(ref_col.reshape(-1, 1), feature_names=["a"])
        comp = ExplanationBatch(comp_col.reshape(-1, 1), feature_names=["a"])

        report = audit_drift(ref, comp)

        expected_w1 = float(wasserstein_distance(ref_col, comp_col))
        expected_ref_std = float(np.std(ref_col, ddof=1))
        expected_std_w = expected_w1 / expected_ref_std

        assert report.metrics["feature_wasserstein_1d"]["a"] == pytest.approx(expected_w1, rel=1e-12)
        assert report.metrics["feature_reference_std"]["a"] == pytest.approx(expected_ref_std, rel=1e-12)
        assert report.metrics["feature_standardized_wasserstein"]["a"] == pytest.approx(expected_std_w, rel=1e-12)

    def test_reference_anchored_binning_handles_out_of_range_comparison_values(self) -> None:
        """5. Bin edges remain anchored to reference and capture out-of-range comparison shifts."""
        ref_col = np.linspace(0.0, 10.0, 100)
        # All comparison values lie far above reference max (10.0)
        comp_col = np.linspace(50.0, 100.0, 50)

        ref = ExplanationBatch(ref_col.reshape(-1, 1), feature_names=["f"])
        comp = ExplanationBatch(comp_col.reshape(-1, 1), feature_names=["f"])

        report = audit_drift(ref, comp, n_bins=10, eps=1e-4)

        # In reference-anchored deciles, all comparison observations fall in the top bin (index 9),
        # while bins 0..8 have count 0 -> floored at 1e-4 then renormalized to sum to 1.0
        p_ref = np.full(10, 0.1)
        p_comp = np.array([1e-4] * 9 + [1.0])
        p_comp = p_comp / float(np.sum(p_comp))
        expected_psi = float(np.sum((p_comp - p_ref) * np.log(p_comp / p_ref)))
        assert report.metrics["feature_effective_bins"]["f"] == 10
        assert report.metrics["feature_psi"]["f"] == pytest.approx(expected_psi, rel=1e-12)
        assert report.metrics["feature_wasserstein_1d"]["f"] == pytest.approx(70.0, rel=1e-9)

    def test_constant_and_zero_variance_distributions(self) -> None:
        """6. Constant distributions: identical -> 0.0; shifted -> raw W1/PSI computed, std_w is None."""
        ref_vals = np.column_stack([
            np.full(20, 2.5),   # constant_same
            np.full(20, 1.0),   # constant_shifted
        ])
        comp_vals = np.column_stack([
            np.full(15, 2.5),   # identical constant
            np.full(15, 4.0),   # shifted constant (+3.0)
        ])
        fnames = ["constant_same", "constant_shifted"]

        ref = ExplanationBatch(ref_vals, feature_names=fnames)
        comp = ExplanationBatch(comp_vals, feature_names=fnames)

        report = audit_drift(ref, comp)

        assert set(report.metrics["zero_variance_features"]) == {"constant_same", "constant_shifted"}
        assert report.metrics["undefined_standardized_wasserstein_features"] == ["constant_shifted"]

        # Identical constant feature
        assert report.metrics["feature_psi"]["constant_same"] == pytest.approx(0.0)
        assert report.metrics["feature_wasserstein_1d"]["constant_same"] == pytest.approx(0.0)
        assert report.metrics["feature_standardized_wasserstein"]["constant_same"] == pytest.approx(0.0)
        assert report.metrics["feature_effective_bins"]["constant_same"] == 1

        # Shifted constant feature
        assert report.metrics["feature_wasserstein_1d"]["constant_shifted"] == pytest.approx(3.0)
        assert report.metrics["feature_standardized_wasserstein"]["constant_shifted"] is None
        assert report.metrics["feature_effective_bins"]["constant_shifted"] == 2
        # 2-bin smoothed + renormalized PSI: ref=[1.0, 1e-4]/(1+1e-4), comp=[1e-4, 1.0]/(1+1e-4)
        p_ref_const = np.array([1.0, 1e-4]) / (1.0 + 1e-4)
        p_comp_const = np.array([1e-4, 1.0]) / (1.0 + 1e-4)
        expected_const_psi = float(np.sum((p_comp_const - p_ref_const) * np.log(p_comp_const / p_ref_const)))
        assert report.metrics["feature_psi"]["constant_shifted"] == pytest.approx(expected_const_psi, rel=1e-12)

        # Aggregate standardized Wasserstein averages over defined features ([0.0] from constant_same)
        assert report.metrics["mean_standardized_wasserstein"] == pytest.approx(0.0)

        # Case where ALL features have zero reference variance and nonzero shift -> mean_std_w is None
        ref_only_shift = ExplanationBatch(np.full((10, 1), 1.0), feature_names=["c"])
        comp_only_shift = ExplanationBatch(np.full((10, 1), 3.0), feature_names=["c"])
        report_undef = audit_drift(ref_only_shift, comp_only_shift)
        assert report_undef.is_assessed is True
        assert report_undef.metrics["mean_wasserstein_1d"] == pytest.approx(2.0)
        assert report_undef.metrics["mean_standardized_wasserstein"] is None
        assert report_undef.metrics["max_standardized_wasserstein"] is None

    def test_tied_and_sparse_distributions_handled_cleanly(self) -> None:
        """7. Zero-inflated, binary discrete, and 95%-tied distributions avoid quantile collapse."""
        # Feature 1: 80% zeros, 20% spread in [1..5]
        ref_sparse = np.concatenate([np.zeros(80), np.linspace(1.0, 5.0, 20)])
        comp_sparse = np.concatenate([np.zeros(40), np.linspace(1.0, 5.0, 60)])

        # Feature 2: Binary discrete {0.0, 1.0}
        ref_binary = np.array([0.0] * 70 + [1.0] * 30)
        comp_binary = np.array([0.0] * 30 + [1.0] * 70)

        # Feature 3: 95% tied at 0.0, 5% positive values (triggers midpoint fallback when decile interior ties collapse)
        ref_heavy_tie = np.concatenate([np.zeros(95), np.array([0.2, 0.4, 0.6, 0.8, 1.0])])
        comp_heavy_tie = np.concatenate([np.zeros(50), np.linspace(0.2, 1.0, 50)])

        ref = ExplanationBatch(
            np.column_stack([ref_sparse, ref_binary, ref_heavy_tie]),
            feature_names=["sparse_80", "binary", "heavy_tie_95"],
        )
        comp = ExplanationBatch(
            np.column_stack([comp_sparse, comp_binary, comp_heavy_tie]),
            feature_names=["sparse_80", "binary", "heavy_tie_95"],
        )

        report = audit_drift(ref, comp)

        assert report.is_assessed is True
        for fname in ["sparse_80", "binary", "heavy_tie_95"]:
            assert report.metrics["feature_effective_bins"][fname] >= 2
            assert report.metrics["feature_psi"][fname] > 0.0
            assert report.metrics["feature_wasserstein_1d"][fname] > 0.0
            assert report.metrics["feature_standardized_wasserstein"][fname] > 0.0

        # Binary feature exact 2-bin PSI check: ref (0.7, 0.3) vs comp (0.3, 0.7)
        expected_binary_psi = (0.3 - 0.7) * math.log(0.3 / 0.7) + (0.7 - 0.3) * math.log(0.7 / 0.3)
        assert report.metrics["feature_effective_bins"]["binary"] == 2
        assert report.metrics["feature_psi"]["binary"] == pytest.approx(expected_binary_psi, rel=1e-12)

    def test_multivariate_energy_distance_diagnostic_and_joint_shift_detection(self) -> None:
        """8. Multivariate Energy Distance matches V-statistic formula, detects joint shift, never scores."""
        rng = np.random.default_rng(7)
        z_ref = rng.normal(0.0, 1.0, size=150)
        z_comp = rng.normal(0.0, 1.0, size=150)

        # Marginal distributions of f0 and f1 are both N(0, 1), but correlation flips +1 -> -1
        ref_mat = np.column_stack([z_ref, z_ref])
        comp_mat = np.column_stack([z_comp, -z_comp])

        ref = ExplanationBatch(ref_mat, feature_names=["f0", "f1"])
        comp = ExplanationBatch(comp_mat, feature_names=["f0", "f1"])

        report = audit_drift(ref, comp)
        expected_energy = _independent_energy_distance(ref_mat, comp_mat)

        assert report.metrics["multivariate_energy_distance"] == pytest.approx(expected_energy, rel=1e-12)
        assert report.metrics["multivariate_energy_distance"] > 0.3
        # Marginals are very similar while multivariate joint dependency shifted strongly
        assert report.metrics["mean_standardized_wasserstein"] < 0.25
        # Diagnostic-only guarantee: score remains None and no arbitrary energy threshold severity is emitted
        assert report.score is None
        energy_findings = [f for f in report.findings if f.metric_name == "multivariate_energy_distance"]
        assert len(energy_findings) == 1
        assert energy_findings[0].severity == Severity.INFO

    def test_feature_alignment_and_mismatch_validation(self) -> None:
        """9. Reordered feature names align cleanly; mismatched counts, names, or classes fail explicitly."""
        rng = np.random.default_rng(99)
        vals = rng.normal(0.0, 1.0, size=(30, 3))
        ref = ExplanationBatch(vals, feature_names=["age", "income", "tenure"], target_class=1)

        # Permuted column order containing exact same distributions per feature name
        comp_reordered = ExplanationBatch(
            vals[:, [2, 0, 1]],
            feature_names=["tenure", "age", "income"],
            target_class=1,
        )
        report = audit_drift(ref, comp_reordered)
        assert report.metrics["features_realigned"] is True
        assert report.metrics["feature_names"] == ("age", "income", "tenure")
        assert report.metrics["mean_psi"] == pytest.approx(0.0, abs=1e-12)
        assert report.metrics["mean_wasserstein_1d"] == pytest.approx(0.0, abs=1e-12)
        assert report.metrics["multivariate_energy_distance"] == pytest.approx(0.0, abs=1e-12)

        # Mismatched feature count -> ShapeMismatchError
        comp_wrong_dim = ExplanationBatch(np.ones((10, 2)), feature_names=["age", "income"], target_class=1)
        with pytest.raises(ShapeMismatchError, match="Feature count mismatch"):
            audit_drift(ref, comp_wrong_dim)

        # Same count, mismatched feature names -> ValidationError
        comp_wrong_names = ExplanationBatch(np.ones((10, 3)), feature_names=["age", "income", "other"], target_class=1)
        with pytest.raises(ValidationError, match="Feature names mismatch"):
            audit_drift(ref, comp_wrong_names)

        # Mismatched target_class -> ValidationError
        comp_wrong_class = ExplanationBatch(vals, feature_names=["age", "income", "tenure"], target_class=0)
        with pytest.raises(ValidationError, match="Target class mismatch"):
            audit_drift(ref, comp_wrong_class)

    def test_evaluated_mask_respected_across_univariate_and_multivariate_metrics(self) -> None:
        """10. Masked-out entries (including shifted values/NaNs) are ignored; sparse rows omit Energy Distance."""
        ref_vals = np.array([
            [1.0, 10.0],
            [2.0, 20.0],
            [3.0, 30.0],
            [9999.0, np.nan],  # Masked out in ref
        ])
        ref_mask = np.array([
            [True, True],
            [True, True],
            [True, True],
            [False, False],
        ])

        comp_vals = np.array([
            [1.0, np.nan],     # f0 evaluated, f1 masked
            [2.0, 20.0],
            [3.0, 30.0],
            [np.inf, 10.0],    # f0 masked, f1 evaluated
        ])
        comp_mask = np.array([
            [True, False],
            [True, True],
            [True, True],
            [False, True],
        ])

        ref = ExplanationBatch(ref_vals, feature_names=["f0", "f1"], evaluated_mask=ref_mask)
        comp = ExplanationBatch(comp_vals, feature_names=["f0", "f1"], evaluated_mask=comp_mask)

        report = audit_drift(ref, comp)

        # Masked NaNs/Infs must NOT trigger non-finite CRITICAL findings
        assert report.metrics["reference_nonfinite_evaluated_count"] == 0
        assert report.metrics["comparison_nonfinite_evaluated_count"] == 0
        assert not any(f.severity == Severity.CRITICAL for f in report.findings)

        # Both features have identical evaluated multisets {1,2,3} and {10,20,30}
        assert report.metrics["feature_psi"]["f0"] == pytest.approx(0.0, abs=1e-12)
        assert report.metrics["feature_psi"]["f1"] == pytest.approx(0.0, abs=1e-12)
        assert report.metrics["feature_wasserstein_1d"]["f0"] == pytest.approx(0.0, abs=1e-12)
        assert report.metrics["feature_wasserstein_1d"]["f1"] == pytest.approx(0.0, abs=1e-12)

        # Now test disjoint per-row sparsity where NO complete rows exist in comparison
        sparse_comp_vals = np.array([
            [1.0, 0.0],
            [0.0, 10.0],
            [2.0, 0.0],
            [0.0, 20.0],
            [3.0, 0.0],
            [0.0, 30.0],
        ])
        sparse_comp_mask = np.array([
            [True, False],
            [False, True],
            [True, False],
            [False, True],
            [True, False],
            [False, True],
        ])
        sparse_comp = ExplanationBatch(sparse_comp_vals, feature_names=["f0", "f1"], evaluated_mask=sparse_comp_mask)
        sparse_report = audit_drift(ref, sparse_comp)

        assert sparse_report.is_assessed is True
        assert sparse_report.metrics["feature_wasserstein_1d"]["f0"] == pytest.approx(0.0)
        assert sparse_report.metrics["feature_wasserstein_1d"]["f1"] == pytest.approx(0.0)
        assert sparse_report.metrics["energy_complete_comparison_samples"] == 0
        assert sparse_report.metrics["multivariate_energy_distance"] is None

    def test_nonfinite_evaluated_values_excluded_and_flagged_critical(self) -> None:
        """11. Non-finite evaluated values are counted, excluded, and emit Severity.CRITICAL."""
        ref_vals = np.array([
            [1.0, 10.0],
            [2.0, np.nan],
            [3.0, 30.0],
            [4.0, 40.0],
        ])
        comp_vals = np.array([
            [1.0, 10.0],
            [np.inf, 20.0],
            [3.0, -np.inf],
            [4.0, 40.0],
        ])

        ref = ExplanationBatch(ref_vals, feature_names=["f0", "f1"])
        comp = ExplanationBatch(comp_vals, feature_names=["f0", "f1"])

        report = audit_drift(ref, comp)

        assert report.is_assessed is True
        assert report.metrics["reference_nonfinite_evaluated_count"] == 1
        assert report.metrics["comparison_nonfinite_evaluated_count"] == 2
        assert report.metrics["feature_valid_counts"]["f0"] == {"reference": 4, "comparison": 3}
        assert report.metrics["feature_valid_counts"]["f1"] == {"reference": 3, "comparison": 3}
        assert math.isfinite(report.metrics["mean_psi"])
        assert math.isfinite(report.metrics["mean_wasserstein_1d"])
        assert report.metrics["energy_complete_reference_samples"] == 3
        assert report.metrics["energy_complete_comparison_samples"] == 2
        assert math.isfinite(report.metrics["multivariate_energy_distance"])

        crit = [f for f in report.findings if f.severity == Severity.CRITICAL]
        assert len(crit) == 1
        assert crit[0].details["reference_nonfinite_evaluated_count"] == 1
        assert crit[0].details["comparison_nonfinite_evaluated_count"] == 2

    def test_invalid_inputs_and_parameters_raise_validation_error(self) -> None:
        """12. Invalid batch types and hyperparameters raise explicit ValidationError."""
        valid = ExplanationBatch(np.ones((5, 2)), feature_names=["a", "b"])

        with pytest.raises(ValidationError, match="reference_batch must be an ExplanationBatch"):
            audit_drift(None, valid)  # type: ignore[arg-type]

        with pytest.raises(ValidationError, match="comparison_batch must be an ExplanationBatch"):
            audit_drift(valid, [[1.0, 2.0]])  # type: ignore[arg-type]

        with pytest.raises(ValidationError, match="n_bins must be an integer >= 2"):
            audit_drift(valid, valid, n_bins=1)

        with pytest.raises(ValidationError, match="n_bins must be an integer >= 2"):
            audit_drift(valid, valid, n_bins=True)  # type: ignore[arg-type]

        with pytest.raises(ValidationError, match="eps must be a finite float strictly in"):
            audit_drift(valid, valid, eps=0.0)

        with pytest.raises(ValidationError, match="eps must be a finite float strictly in"):
            audit_drift(valid, valid, eps=0.5)

        with pytest.raises(ValidationError, match="eps must be a finite float strictly in"):
            audit_drift(valid, valid, eps=np.nan)

        with pytest.raises(ValidationError, match="min_samples must be an integer >= 2"):
            audit_drift(valid, valid, min_samples=1)

        with pytest.raises(ValidationError, match="zero_threshold must be a finite non-negative"):
            audit_drift(valid, valid, zero_threshold=-1e-5)

    def test_insufficient_data_sets_is_assessed_false_and_none_metrics(self) -> None:
        """13. Single-row batches, fully masked batches, or all-NaN batches yield is_assessed=False."""
        # Case A: n_instances = 1 (< min_samples=2)
        b_one = ExplanationBatch(np.array([[1.0, 2.0]]), feature_names=["a", "b"])
        rep_one = audit_drift(b_one, b_one)
        assert rep_one.is_assessed is False
        assert rep_one.score is None
        assert rep_one.metrics["mean_psi"] is None
        assert rep_one.metrics["mean_wasserstein_1d"] is None
        assert rep_one.metrics["mean_standardized_wasserstein"] is None
        assert rep_one.metrics["multivariate_energy_distance"] is None
        assert rep_one.metrics["assessable_features_count"] == 0
        assert rep_one.metrics["insufficient_data_features"] == ["a", "b"]
        assert any("Insufficient Data" in f.title for f in rep_one.findings)

        # Case B: All evaluated entries NaN
        b_nan = ExplanationBatch(np.full((4, 2), np.nan), feature_names=["a", "b"])
        b_ok = ExplanationBatch(np.ones((4, 2)), feature_names=["a", "b"])
        rep_nan = audit_drift(b_nan, b_ok)
        assert rep_nan.is_assessed is False
        assert rep_nan.score is None
        assert rep_nan.metrics["reference_nonfinite_evaluated_count"] == 8
        assert any(f.severity == Severity.CRITICAL for f in rep_nan.findings)

        # Case C: Partial insufficient data (f0 assessable, f1 masked to < 2)
        mask_partial = np.array([
            [True, True],
            [True, False],
            [True, False],
        ])
        b_ref_p = ExplanationBatch(np.array([[1.0, 5.0], [2.0, 6.0], [3.0, 7.0]]), feature_names=["f0", "f1"], evaluated_mask=mask_partial)
        b_comp_p = ExplanationBatch(np.array([[2.0, 5.0], [3.0, 6.0], [4.0, 7.0]]), feature_names=["f0", "f1"], evaluated_mask=mask_partial)
        rep_partial = audit_drift(b_ref_p, b_comp_p)
        assert rep_partial.is_assessed is True
        assert rep_partial.metrics["assessable_features_count"] == 1
        assert rep_partial.metrics["insufficient_data_features"] == ["f1"]
        assert rep_partial.metrics["feature_psi"]["f1"] is None
        assert rep_partial.metrics["feature_psi"]["f0"] is not None

    def test_reproducibility_and_input_immutability(self) -> None:
        """14. Repeated calls produce identical outputs and never mutate input batches."""
        rng = np.random.default_rng(2024)
        ref = ExplanationBatch(rng.normal(0.0, 1.0, size=(50, 3)), feature_names=["f0", "f1", "f2"])
        comp = ExplanationBatch(rng.normal(0.5, 1.2, size=(40, 3)), feature_names=["f2", "f0", "f1"])

        r1 = audit_drift(ref, comp)
        r2 = audit_drift(ref, comp)

        assert r1.metrics == r2.metrics
        assert r1.findings == r2.findings
        assert r1.score is None and r2.score is None
        assert ref.values.flags.writeable is False
        assert comp.values.flags.writeable is False

    def test_cross_feature_aggregation_mean_and_max(self) -> None:
        """15. Aggregate mean_* and max_* metrics equal exact mean and max over assessable features."""
        ref = ExplanationBatch(
            np.column_stack([
                np.linspace(0.0, 1.0, 30),
                np.linspace(0.0, 2.0, 30),
                np.linspace(-1.0, 1.0, 30),
            ]),
            feature_names=["f0", "f1", "f2"],
        )
        comp = ExplanationBatch(
            np.column_stack([
                np.linspace(0.0, 1.0, 30),   # 0 drift
                np.linspace(1.0, 3.0, 30),   # moderate drift
                np.linspace(3.0, 5.0, 30),   # large drift
            ]),
            feature_names=["f0", "f1", "f2"],
        )

        report = audit_drift(ref, comp)

        psis = [report.metrics["feature_psi"][f] for f in ["f0", "f1", "f2"]]
        w1s = [report.metrics["feature_wasserstein_1d"][f] for f in ["f0", "f1", "f2"]]
        std_ws = [report.metrics["feature_standardized_wasserstein"][f] for f in ["f0", "f1", "f2"]]

        assert report.metrics["mean_psi"] == pytest.approx(float(np.mean(psis)), rel=1e-12)
        assert report.metrics["max_psi"] == pytest.approx(float(np.max(psis)), rel=1e-12)
        assert report.metrics["mean_wasserstein_1d"] == pytest.approx(float(np.mean(w1s)), rel=1e-12)
        assert report.metrics["max_wasserstein_1d"] == pytest.approx(float(np.max(w1s)), rel=1e-12)
        assert report.metrics["mean_standardized_wasserstein"] == pytest.approx(float(np.mean(std_ws)), rel=1e-12)
        assert report.metrics["max_standardized_wasserstein"] == pytest.approx(float(np.max(std_ws)), rel=1e-12)

    def test_global_importance_ranking_separated_from_distributional_drift(self) -> None:
        """16. Preserved ranking under large distributional shift vs flipped ranking."""
        rng = np.random.default_rng(55)
        f0 = np.abs(rng.normal(3.0, 0.2, size=80))
        f1 = np.abs(rng.normal(2.0, 0.2, size=80))
        f2 = np.abs(rng.normal(1.0, 0.2, size=80))
        ref = ExplanationBatch(np.column_stack([f0, f1, f2]), feature_names=["f0", "f1", "f2"])

        # Uniform 5x positive scaling: huge distributional drift, identical importance order f0 > f1 > f2
        comp_scaled = ExplanationBatch(5.0 * np.column_stack([f0, f1, f2]), feature_names=["f0", "f1", "f2"])
        rep_scaled = audit_drift(ref, comp_scaled)

        assert rep_scaled.metrics["mean_psi"] > 1.0
        assert rep_scaled.metrics["mean_wasserstein_1d"] > 3.0
        assert rep_scaled.metrics["importance_ranking_spearman"] == pytest.approx(1.0)
        assert rep_scaled.metrics["top_importance_feature_reference"] == "f0"
        assert rep_scaled.metrics["top_importance_feature_comparison"] == "f0"
        assert rep_scaled.metrics["top_importance_feature_changed"] is False

        # Reversed importance order: f2 > f1 > f0
        comp_flipped = ExplanationBatch(np.column_stack([f2, f1, f0]), feature_names=["f0", "f1", "f2"])
        rep_flipped = audit_drift(ref, comp_flipped)

        assert rep_flipped.metrics["importance_ranking_spearman"] == pytest.approx(-1.0)
        assert rep_flipped.metrics["top_importance_feature_reference"] == "f0"
        assert rep_flipped.metrics["top_importance_feature_comparison"] == "f2"
        assert rep_flipped.metrics["top_importance_feature_changed"] is True
        assert any(f.metric_name == "importance_ranking_spearman" for f in rep_flipped.findings)

    def test_psi_smoothing_renormalization_empty_bins_and_constant_reference(self) -> None:
        """17. Verify renormalization after eps floor with prominent eps=0.05 on empty bins and constant ref."""
        eps = 0.05
        # Multi-bin case with empty comparison bins
        ref_col = np.arange(100, dtype=np.float64)
        comp_col = np.concatenate([np.full(50, 95.0), np.full(50, 5.0)])  # 8 of 10 bins empty

        # Constant reference case
        ref_const = np.full(100, 3.0)
        comp_const = np.concatenate([np.full(70, 3.0), np.full(30, 8.0)])

        ref = ExplanationBatch(np.column_stack([ref_col, ref_const]), feature_names=["multi", "const"])
        comp = ExplanationBatch(np.column_stack([comp_col, comp_const]), feature_names=["multi", "const"])

        report = audit_drift(ref, comp, n_bins=10, eps=eps)

        # Manual normalized multi-bin PSI
        q_edges = np.quantile(ref_col, np.linspace(0.0, 1.0, 11))
        edges = np.concatenate(([-np.inf], q_edges[1:-1], [np.inf]))
        rc, _ = np.histogram(ref_col, bins=edges)
        cc, _ = np.histogram(comp_col, bins=edges)
        pr = np.maximum(eps, rc / 100.0)
        pr /= pr.sum()
        pc = np.maximum(eps, cc / 100.0)
        pc /= pc.sum()
        expected_multi = float(np.sum((pc - pr) * np.log(pc / pr)))

        # Manual normalized constant-ref PSI (eps=0.05 makes normalization difference ~5%)
        pr_c = np.maximum(eps, np.array([1.0, 0.0]))
        pr_c /= pr_c.sum()
        pc_c = np.maximum(eps, np.array([0.7, 0.3]))
        pc_c /= pc_c.sum()
        expected_const = float(np.sum((pc_c - pr_c) * np.log(pc_c / pr_c)))

        assert report.metrics["feature_psi"]["multi"] == pytest.approx(expected_multi, rel=1e-12)
        assert report.metrics["feature_psi"]["const"] == pytest.approx(expected_const, rel=1e-12)
        assert report.metrics["feature_psi"]["multi"] >= 0.0 and math.isfinite(report.metrics["feature_psi"]["multi"])
        assert report.metrics["feature_psi"]["const"] >= 0.0 and math.isfinite(report.metrics["feature_psi"]["const"])

    def test_bin_resolution_diagnostics_distinguish_causes_and_fallback(self) -> None:
        """18. Distinguish insufficient samples, low-sample bins, tied quantiles, and natural low-cardinality."""
        # Build 100-row dataset with mixed masks for low-sample and insufficient-data cases
        ref_vals = np.zeros((100, 5), dtype=np.float64)
        comp_vals = np.zeros((100, 5), dtype=np.float64)
        ref_mask = np.ones((100, 5), dtype=bool)
        comp_mask = np.ones((100, 5), dtype=bool)

        # Col 0 ("insufficient"): only 1 evaluated row (< min_samples=2)
        ref_mask[1:, 0] = False
        comp_mask[1:, 0] = False
        ref_vals[:, 0] = 1.0
        comp_vals[:, 0] = 2.0

        # Col 1 ("low_sample"): 5 evaluated distinct rows (min_samples=2 <= 5 < n_bins=10)
        ref_mask[5:, 1] = False
        comp_mask[5:, 1] = False
        ref_vals[:5, 1] = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
        comp_vals[:5, 1] = np.array([2.0, 3.0, 4.0, 5.0, 6.0])

        # Col 2 ("moderate_ties"): 55% zeros + 45 distinct values -> >= 4 quantile boundaries survive,
        # yet n_eff_bins < 10 -> identified in tied_quantile_bin_resolution_features
        ref_vals[:, 2] = np.concatenate([np.zeros(55), np.linspace(1.0, 45.0, 45)])
        comp_vals[:, 2] = np.concatenate([np.zeros(25), np.linspace(1.0, 45.0, 75)])

        # Col 3 ("low_cardinality"): 100 rows taking only {0.0, 1.0, 2.0} -> n_eff_bins == 3, NOT an error
        ref_vals[:, 3] = np.array([0.0] * 50 + [1.0] * 30 + [2.0] * 20)
        comp_vals[:, 3] = np.array([0.0] * 20 + [1.0] * 40 + [2.0] * 40)

        # Col 4 ("heavy_tie_fallback"): 85% zeros + 15 distinct values -> only 1 raw decile survived (> min_r),
        # so deliberate fallback recovers resolution instead of collapsing to 2 bins
        ref_vals[:, 4] = np.concatenate([np.zeros(85), np.linspace(1.0, 15.0, 15)])
        comp_vals[:, 4] = np.concatenate([np.zeros(40), np.linspace(1.0, 15.0, 60)])

        fnames = ["insufficient", "low_sample", "moderate_ties", "low_cardinality", "heavy_tie_fallback"]
        ref = ExplanationBatch(ref_vals, feature_names=fnames, evaluated_mask=ref_mask)
        comp = ExplanationBatch(comp_vals, feature_names=fnames, evaluated_mask=comp_mask)

        report = audit_drift(ref, comp, n_bins=10)

        # Insufficient data vs reduced effective bin count are cleanly separated
        assert report.metrics["insufficient_data_features"] == ["insufficient"]
        assert report.metrics["feature_effective_bins"]["insufficient"] is None

        assert "low_sample" in report.metrics["low_sample_bin_resolution_features"]
        assert report.metrics["feature_effective_bins"]["low_sample"] == 5

        assert "moderate_ties" in report.metrics["tied_quantile_bin_resolution_features"]
        assert report.metrics["feature_effective_bins"]["moderate_ties"] < 10
        assert "moderate_ties" in report.metrics["low_bin_resolution_features"]

        # Naturally low-cardinality distribution has exact n_eff_bins=3, is in low_cardinality_features,
        # and is NOT classified as an error (no HIGH/CRITICAL findings)
        assert report.metrics["feature_effective_bins"]["low_cardinality"] == 3
        assert report.metrics["low_cardinality_features"] == ["low_cardinality"]
        assert "low_cardinality" not in report.metrics["tied_quantile_bin_resolution_features"]
        assert "low_cardinality" not in report.metrics["low_sample_bin_resolution_features"]
        assert not any(f.severity in (Severity.HIGH, Severity.CRITICAL) for f in report.findings)

        # Substantial tie-collapse fallback produces > 2 bins deliberately (versus 2 without fallback)
        edges_fallback = _build_reference_bin_edges(ref_vals[:, 4], n_bins=10)
        assert edges_fallback is not None
        assert report.metrics["feature_effective_bins"]["heavy_tie_fallback"] == len(edges_fallback) - 1
        assert report.metrics["feature_effective_bins"]["heavy_tie_fallback"] >= 5

        # Finding for reduced PSI bin resolution is INFO with full breakdown
        res_findings = [f for f in report.findings if f.title == "Reduced PSI Bin Resolution Observed"]
        assert len(res_findings) == 1
        assert res_findings[0].severity == Severity.INFO

    def test_energy_distance_square_root_convention_documented_and_consistent(self) -> None:
        """19. Verify square-root Energy Distance convention both mathematically and in report metadata/findings."""
        rng = np.random.default_rng(11)
        ref_mat = rng.normal(0.0, 1.0, size=(60, 2))
        comp_mat = rng.normal(1.2, 1.0, size=(60, 2))

        ref = ExplanationBatch(ref_mat, feature_names=["x", "y"])
        comp = ExplanationBatch(comp_mat, feature_names=["x", "y"])

        report = audit_drift(ref, comp)

        # Squared energy statistic = 2*E||X-Y|| - E||X-X'|| - E||Y-Y'||
        ref_std = np.std(ref_mat, axis=0, ddof=1)
        x = comp_mat / ref_std
        y = ref_mat / ref_std
        d_sq = (
            2.0 * float(np.mean(cdist(x, y)))
            - float(np.mean(cdist(x, x)))
            - float(np.mean(cdist(y, y)))
        )

        reported = report.metrics["multivariate_energy_distance"]
        assert reported is not None
        assert reported == pytest.approx(math.sqrt(d_sq), rel=1e-12)
        assert reported**2 == pytest.approx(d_sq, rel=1e-12)
        assert report.metrics["energy_distance_convention"] == "square_root"
        assert report.score is None

        energy_finding = [f for f in report.findings if f.metric_name == "multivariate_energy_distance"][0]
        assert "square-root" in energy_finding.description.lower()
        assert energy_finding.details["energy_distance_convention"] == "square_root"

    def test_importance_ranking_ties_and_spearman_no_double_ranking(self) -> None:
        """20. Tied feature importance magnitudes yield exact fractional-rank Spearman without double ranking."""
        # Reference mean |attr|: f0=3.0, f1=2.0, f2=2.0 (tie), f3=1.0
        ref_vals = np.array([
            [3.0, 2.0, -2.0, 1.0],
            [3.0, -2.0, 2.0, -1.0],
        ])
        # Comparison mean |attr|: f0=4.0, f1=4.0 (tie), f2=2.0, f3=1.0
        comp_vals = np.array([
            [4.0, 4.0, 2.0, 1.0],
            [4.0, 4.0, 2.0, 1.0],
        ])

        ref = ExplanationBatch(ref_vals, feature_names=["f0", "f1", "f2", "f3"])
        comp = ExplanationBatch(comp_vals, feature_names=["f0", "f1", "f2", "f3"])

        report = audit_drift(ref, comp)

        mags_ref = np.array([3.0, 2.0, 2.0, 1.0])
        mags_comp = np.array([4.0, 4.0, 2.0, 1.0])
        expected_rho = float(spearmanr(mags_ref, mags_comp).statistic)
        assert report.metrics["importance_ranking_spearman"] == pytest.approx(expected_rho, rel=1e-12)

        # Direct check that _compute_spearman does not re-rank already-ranked fractional inputs:
        # passing ranks directly yields exact Pearson on ranks, not Spearman of ranks (same if monotone,
        # but with fractional tie vectors [1.0, 2.5, 2.5, 4.0] and [1.5, 1.5, 3.0, 4.0] it matches scipy)
        assert _compute_spearman(np.array([1.0, 2.5, 2.5, 4.0]), np.array([1.5, 1.5, 3.0, 4.0])) == pytest.approx(
            expected_rho, rel=1e-12
        )

        # All-tied importance in one batch -> correlation undefined (None)
        all_tied = ExplanationBatch(np.ones((4, 3)), feature_names=["a", "b", "c"])
        distinct = ExplanationBatch(np.array([[1.0, 2.0, 3.0], [1.0, 2.0, 3.0]]), feature_names=["a", "b", "c"])
        rep_all_tied = audit_drift(all_tied, distinct)
        assert rep_all_tied.metrics["importance_ranking_spearman"] is None

    def test_metadata_preserves_custom_keys_and_protects_canonical_fields(self) -> None:
        """21. User metadata cannot overwrite canonical config fields; custom keys are retained."""
        ref = ExplanationBatch(
            np.array([[0.1, 0.2], [0.3, 0.4], [0.5, 0.6]]),
            feature_names=["f0", "f1"],
            target_class=1,
        )
        comp = ExplanationBatch(
            np.array([[0.2, 0.1], [0.4, 0.3], [0.6, 0.5]]),
            feature_names=["f1", "f0"],  # Reordered -> features_realigned=True
            target_class=1,
        )
        user_meta = {
            "n_bins": 999,
            "eps": 0.42,
            "min_samples": 100,
            "zero_threshold": 5.0,
            "target_class": 0,
            "features_realigned": False,
            "composite_scoring": "custom_override",
            "custom_tag": "release-check",
            "owner": "mrm-team",
        }
        original_copy = dict(user_meta)

        report = audit_drift(
            ref,
            comp,
            n_bins=5,
            eps=1e-3,
            min_samples=2,
            zero_threshold=1e-9,
            metadata=user_meta,
        )

        # Canonical execution metadata must reflect actual parameters & behavior
        assert report.metadata["n_bins"] == 5
        assert report.metadata["eps"] == 1e-3
        assert report.metadata["min_samples"] == 2
        assert report.metadata["zero_threshold"] == 1e-9
        assert report.metadata["target_class"] == 1
        assert report.metadata["features_realigned"] is True
        assert report.metadata["composite_scoring"] == "deferred"

        # Non-reserved custom metadata must be preserved
        assert report.metadata["custom_tag"] == "release-check"
        assert report.metadata["owner"] == "mrm-team"

        # Input metadata dict must not be mutated
        assert user_meta == original_copy

    def test_target_class_consistency_matrix(self) -> None:
        """Drift target_class handling matches consistency across None and non-None combinations."""
        ref_vals = np.array([[0.1, 0.2], [0.3, 0.4], [0.5, 0.6]])
        comp_vals = np.array([[0.2, 0.3], [0.4, 0.5], [0.6, 0.7]])
        fnames = ["f0", "f1"]

        # Both None -> allowed, resolved target_class is None
        rep_none = audit_drift(
            ExplanationBatch(ref_vals, feature_names=fnames, target_class=None),
            ExplanationBatch(comp_vals, feature_names=fnames, target_class=None),
            min_samples=2,
        )
        assert rep_none.metadata["target_class"] is None
        assert rep_none.metrics["target_class"] is None

        # Same non-None -> allowed, resolved target_class is 1
        rep_same = audit_drift(
            ExplanationBatch(ref_vals, feature_names=fnames, target_class=1),
            ExplanationBatch(comp_vals, feature_names=fnames, target_class=1),
            min_samples=2,
        )
        assert rep_same.metadata["target_class"] == 1
        assert rep_same.metrics["target_class"] == 1

        # One None and one specified (both orders) -> allowed, resolves to specified class
        rep_none_ref = audit_drift(
            ExplanationBatch(ref_vals, feature_names=fnames, target_class=None),
            ExplanationBatch(comp_vals, feature_names=fnames, target_class=1),
            min_samples=2,
        )
        assert rep_none_ref.metadata["target_class"] == 1
        assert rep_none_ref.metrics["target_class"] == 1

        rep_none_comp = audit_drift(
            ExplanationBatch(ref_vals, feature_names=fnames, target_class=1),
            ExplanationBatch(comp_vals, feature_names=fnames, target_class=None),
            min_samples=2,
        )
        assert rep_none_comp.metadata["target_class"] == 1
        assert rep_none_comp.metrics["target_class"] == 1

        # Conflicting non-None -> ValidationError
        with pytest.raises(ValidationError, match="Target class mismatch"):
            audit_drift(
                ExplanationBatch(ref_vals, feature_names=fnames, target_class=0),
                ExplanationBatch(comp_vals, feature_names=fnames, target_class=1),
                min_samples=2,
            )

