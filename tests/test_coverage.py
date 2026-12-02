"""Comprehensive unit tests for the refined Operational Coverage Auditor."""

import numpy as np
import pytest

from xai_auditor import (
    AuditReport,
    ExplanationBatch,
    Finding,
    Severity,
    ValidationError,
    audit_coverage,
)


class TestCoverageAuditorRefined:
    """Test suite for refined audit_coverage."""

    def test_dense_shap_batch_all_finite(self) -> None:
        """Dense SHAP batch with all finite values has FCR=1.0 and 0 NaN/Inf."""
        values = np.array([
            [1.2, -0.5, 0.3, 0.8],
            [0.1, 0.4, -0.9, 0.2],
            [-0.7, 1.1, 0.4, -0.3],
        ])
        batch = ExplanationBatch(values, explainer_name="shap")
        report = audit_coverage(batch)

        assert isinstance(report, AuditReport)
        assert report.dimension == "coverage"
        assert report.is_assessed is True
        assert report.score is None  # Score deferred
        assert report.metrics["feature_coverage_ratio"] == 1.0
        assert report.metrics["nan_count"] == 0
        assert report.metrics["inf_count"] == 0
        assert report.metrics["degeneracy_rate"] == 0.0
        assert report.metrics["total_evaluated_entries"] == 12
        assert report.metrics["finite_evaluated_entries"] == 12
        assert 0.0 < report.metrics["gini_coefficient"] < 1.0

        severities = [f.severity for f in report.findings]
        assert Severity.CRITICAL not in severities

    def test_sparse_lime_batch_with_valid_evaluated_mask(self) -> None:
        """Sparse LIME batch with valid mask counts only evaluated entries."""
        values = np.array([
            [0.5, 0.0, 0.0, -0.8],
            [0.0, 1.2, 0.0, 0.4],
            [0.0, -0.6, 0.9, 0.0],
        ])
        mask = np.array([
            [True, False, False, True],
            [False, True, False, True],
            [False, True, True, False],
        ])
        batch = ExplanationBatch(values, evaluated_mask=mask, explainer_name="lime")
        report = audit_coverage(batch)

        assert report.metrics["total_evaluated_entries"] == 6
        assert report.metrics["finite_evaluated_entries"] == 6
        assert report.metrics["feature_coverage_ratio"] == 1.0
        assert report.metrics["nan_count"] == 0
        assert report.metrics["assessable_instance_count"] == 3
        assert report.metrics["per_instance_fcr"] == [1.0, 1.0, 1.0]

    def test_nan_values_in_evaluated_entries(self) -> None:
        """NaN values in evaluated entries are detected as CRITICAL findings."""
        values = np.array([
            [1.0, np.nan, 0.5],
            [0.2, 0.8, -0.4],
        ])
        batch = ExplanationBatch(values)
        report = audit_coverage(batch)

        assert report.metrics["nan_count"] == 1
        assert report.metrics["nan_rate"] == pytest.approx(1.0 / 6.0)
        assert report.metrics["feature_coverage_ratio"] == pytest.approx(5.0 / 6.0)

        crit_findings = [f for f in report.findings if f.severity == Severity.CRITICAL]
        assert len(crit_findings) >= 1
        assert "NaN Values Detected" in crit_findings[0].title

    def test_positive_and_negative_infinity_in_evaluated_entries(self) -> None:
        """+Inf and -Inf values in evaluated entries are detected as CRITICAL findings."""
        values = np.array([
            [np.inf, 0.5],
            [-np.inf, 0.2],
        ])
        batch = ExplanationBatch(values)
        report = audit_coverage(batch)

        assert report.metrics["pos_inf_count"] == 1
        assert report.metrics["neg_inf_count"] == 1
        assert report.metrics["inf_count"] == 2
        assert report.metrics["inf_rate"] == 0.5
        assert report.metrics["feature_coverage_ratio"] == 0.5

        crit_findings = [f for f in report.findings if f.severity == Severity.CRITICAL and "Infinite" in f.title]
        assert len(crit_findings) == 1
        assert crit_findings[0].details["pos_inf_count"] == 1
        assert crit_findings[0].details["neg_inf_count"] == 1

    def test_nan_and_inf_in_masked_out_entries_not_counted(self) -> None:
        """NaN and Inf in unevaluated (masked=False) entries must NOT count as failures."""
        values = np.array([
            [0.8, np.nan, np.inf, -0.3],
        ])
        mask = np.array([
            [True, False, False, True],
        ])
        batch = ExplanationBatch(values, evaluated_mask=mask)
        report = audit_coverage(batch)

        assert report.metrics["total_evaluated_entries"] == 2
        assert report.metrics["finite_evaluated_entries"] == 2
        assert report.metrics["nan_count"] == 0
        assert report.metrics["inf_count"] == 0
        assert report.metrics["feature_coverage_ratio"] == 1.0

        severities = [f.severity for f in report.findings]
        assert Severity.CRITICAL not in severities

    def test_all_zero_attribution_vectors_identified_as_degenerate(self) -> None:
        """Requirement 1 & 6: All-zero evaluated vectors are identified as degenerate."""
        values = np.array([
            [0.0, 0.0, 0.0],
            [1.2, -0.5, 0.8],
        ])
        batch = ExplanationBatch(values)
        report = audit_coverage(batch)

        assert report.metrics["all_zero_instance_count"] == 1
        assert report.metrics["degenerate_instance_count"] == 1
        assert report.metrics["degeneracy_rate"] == 0.5
        assert report.metrics["assessable_instance_count"] == 2

        deg_findings = [f for f in report.findings if "Degenerate" in f.title]
        assert len(deg_findings) == 1
        assert 0 in deg_findings[0].details["degenerate_instances"]

    def test_equal_nonzero_attribution_vectors_not_degenerate(self) -> None:
        """Requirement 1 & 2: Equal non-zero vectors must NOT be classified as degenerate."""
        # Vector [1.0, 1.0, 1.0] has variance 0, but is NOT degenerate under the corrected rule
        values = np.array([
            [1.0, 1.0, 1.0],
            [0.5, 0.5, 0.5],
        ])
        batch = ExplanationBatch(values)
        report = audit_coverage(batch)

        assert report.metrics["all_zero_instance_count"] == 0
        assert report.metrics["degenerate_instance_count"] == 0
        assert report.metrics["degeneracy_rate"] == 0.0
        # Gini for equal magnitude is 0.0
        assert report.metrics["gini_coefficient"] == 0.0

    def test_vectors_with_some_zero_attributions(self) -> None:
        """Partially zero attribution vectors generate an INFO diagnostic, not an error."""
        values = np.array([
            [1.5, 0.0, -0.8],
            [0.2, 0.4, 0.9],
        ])
        batch = ExplanationBatch(values)
        report = audit_coverage(batch)

        assert report.metrics["all_zero_instance_count"] == 0
        assert report.metrics["degenerate_instance_count"] == 0
        assert report.metrics["instances_with_zero_attributions_count"] == 1

        info_findings = [f for f in report.findings if "Zero Attribution" in f.title]
        assert len(info_findings) == 1
        assert info_findings[0].severity == Severity.INFO

    def test_single_evaluated_feature_not_degenerate(self) -> None:
        """Single evaluated feature with non-zero attribution is NOT degenerate."""
        values = np.array([
            [0.0, 1.5, 0.0],
        ])
        mask = np.array([
            [False, True, False],
        ])
        batch = ExplanationBatch(values, evaluated_mask=mask)
        report = audit_coverage(batch)

        assert report.metrics["total_evaluated_entries"] == 1
        assert report.metrics["degenerate_instance_count"] == 0
        assert report.metrics["degeneracy_rate"] == 0.0
        assert report.metrics["feature_coverage_ratio"] == 1.0
        assert report.metrics["gini_coefficient"] == 0.0

    def test_empty_evaluation_instances_excluded_from_degeneracy(self) -> None:
        """Requirement 2, 3, 4: Empty evaluations excluded from degeneracy, per-instance FCR is None."""
        values = np.array([
            [1.0, 2.0],
            [0.0, 0.0],  # empty evaluation
            [0.0, 0.0],  # all-zero evaluated
        ])
        mask = np.array([
            [True, True],    # Instance 0: assessable, non-degenerate
            [False, False],  # Instance 1: empty evaluation (unassessed)
            [True, True],    # Instance 2: assessable, all-zero -> degenerate
        ])
        batch = ExplanationBatch(values, evaluated_mask=mask)
        report = audit_coverage(batch)

        assert report.metrics["empty_evaluation_instances_count"] == 1
        assert report.metrics["assessable_instance_count"] == 2
        # Only instance 2 is degenerate
        assert report.metrics["degenerate_instance_count"] == 1
        # Degeneracy rate is 1 / 2 (assessable), NOT 2/3 or 1/3
        assert report.metrics["degeneracy_rate"] == 0.5

        # Per-instance FCR for instance 1 is None
        assert report.metrics["per_instance_fcr"][0] == 1.0
        assert report.metrics["per_instance_fcr"][1] is None
        assert report.metrics["per_instance_fcr"][2] == 1.0

        # Per-instance Gini for instance 1 is None
        assert report.metrics["per_instance_gini"][1] is None

    def test_degeneracy_rate_none_when_no_assessable_instances(self) -> None:
        """Requirement 2: If no assessable instances exist, degeneracy_rate is None."""
        values = np.array([[1.0, 2.0], [3.0, 4.0]])
        mask = np.array([[False, False], [False, False]])
        batch = ExplanationBatch(values, evaluated_mask=mask)
        report = audit_coverage(batch)

        assert report.metrics["assessable_instance_count"] == 0
        assert report.metrics["degenerate_instance_count"] == 0
        assert report.metrics["degeneracy_rate"] is None
        assert report.metrics["feature_coverage_ratio"] is None
        assert report.metrics["gini_coefficient"] is None

    def test_gini_aggregation_excludes_empty_and_entirely_nonfinite(self) -> None:
        """Requirement 4: Aggregate Gini excludes empty and entirely non-finite instances."""
        values = np.array([
            [10.0, 0.0, 0.0, 0.0],  # Instance 0: Gini = 0.75
            [0.0, 0.0, 0.0, 0.0],   # Instance 1: empty evaluation (masked False)
            [np.nan, np.inf, np.nan, -np.inf], # Instance 2: entirely non-finite
            [1.0, 1.0, 1.0, 1.0],   # Instance 3: Gini = 0.0
        ])
        mask = np.array([
            [True, True, True, True],
            [False, False, False, False],
            [True, True, True, True],
            [True, True, True, True],
        ])
        batch = ExplanationBatch(values, evaluated_mask=mask)
        report = audit_coverage(batch)

        # Instance 1 (empty) and Instance 2 (entirely non-finite) must have Gini = None
        assert report.metrics["per_instance_gini"][0] == pytest.approx(0.75, abs=1e-2)
        assert report.metrics["per_instance_gini"][1] is None
        assert report.metrics["per_instance_gini"][2] is None
        assert report.metrics["per_instance_gini"][3] == 0.0

        # Aggregate Gini is mean of only eligible instances [0.75, 0.0] = 0.375
        assert report.metrics["gini_coefficient"] == pytest.approx(0.375, abs=1e-2)

    def test_aggregate_gini_none_when_no_eligible_instances(self) -> None:
        """Requirement 4: If no eligible instances exist, aggregate Gini is None."""
        values = np.array([
            [np.nan, np.nan],
            [np.inf, -np.inf],
        ])
        batch = ExplanationBatch(values)
        report = audit_coverage(batch)

        assert report.metrics["per_instance_gini"] == [None, None]
        assert report.metrics["gini_coefficient"] is None

    def test_batch_input_immutability_preserved(self) -> None:
        """Input batch immutability is preserved."""
        values = np.array([[1.0, -2.0], [3.0, 4.0]])
        batch = ExplanationBatch(values)
        _ = audit_coverage(batch)

        assert batch.values.flags.writeable is False
        with pytest.raises(ValueError, match="read-only"):
            batch.values[0, 0] = 999.0

    def test_invalid_input_type_raises_validation_error(self) -> None:
        """Non-ExplanationBatch input raises explicit ValidationError."""
        with pytest.raises(ValidationError, match="Expected ExplanationBatch instance"):
            audit_coverage([[1.0, 2.0]])  # type: ignore[arg-type]

        with pytest.raises(ValidationError, match="Expected ExplanationBatch instance"):
            audit_coverage(None)  # type: ignore[arg-type]

    @pytest.mark.parametrize(
        "bad_threshold",
        [-1e-12, -1, np.nan, float("nan"), np.inf, -np.inf, True, False, np.bool_(True), np.bool_(False), "0.0", None, [0.0]],
    )
    def test_invalid_zero_threshold_raises_validation_error(self, bad_threshold) -> None:
        """Invalid zero_threshold (negative, NaN, Inf, bool, non-numeric) raises ValidationError."""
        batch = ExplanationBatch(np.array([[1.0, 2.0]]))
        with pytest.raises(ValidationError, match="zero_threshold"):
            audit_coverage(batch, zero_threshold=bad_threshold)

    @pytest.mark.parametrize("good_threshold", [0, 0.0, 1e-12, np.int64(0), np.float64(1e-6)])
    def test_valid_zero_threshold_python_and_numpy_scalars(self, good_threshold) -> None:
        """Valid finite non-negative Python and NumPy scalar zero_threshold values are accepted."""
        batch = ExplanationBatch(np.array([[1.0, 2.0]]))
        report = audit_coverage(batch, zero_threshold=good_threshold)
        assert report.is_assessed is True
        assert report.metrics["degeneracy_rate"] == 0.0

    def test_unassessed_when_no_evaluated_entries_and_consistent_none_metrics(self) -> None:
        """No evaluated entries -> is_assessed=False and quantitative rate metrics are None."""
        batch = ExplanationBatch(
            np.array([[1.0, 2.0], [3.0, 4.0]]),
            evaluated_mask=np.array([[False, False], [False, False]]),
        )
        report = audit_coverage(batch)

        assert report.is_assessed is False
        assert report.metrics["total_evaluated_entries"] == 0
        assert report.metrics["assessable_instance_count"] == 0
        assert report.metrics["feature_coverage_ratio"] is None
        assert report.metrics["gini_coefficient"] is None
        assert report.metrics["degeneracy_rate"] is None
        assert report.metrics["nan_rate"] is None
        assert report.metrics["inf_rate"] is None
        assert report.metrics["per_instance_fcr"] == [None, None]
        assert report.metrics["per_instance_gini"] == [None, None]
        assert any("Instances With Zero Evaluated Features" in f.title for f in report.findings)

    def test_zero_valued_genuine_metrics_remain_assessed(self) -> None:
        """Genuine numerical assessments equal to 0.0 retain is_assessed=True."""
        # Case A: All evaluated entries non-finite -> genuine feature_coverage_ratio == 0.0
        batch_all_nan = ExplanationBatch(np.array([[np.nan, np.nan]]))
        rep_fcr_zero = audit_coverage(batch_all_nan)
        assert rep_fcr_zero.is_assessed is True
        assert rep_fcr_zero.metrics["feature_coverage_ratio"] == 0.0
        assert rep_fcr_zero.metrics["nan_rate"] == 1.0
        assert rep_fcr_zero.metrics["gini_coefficient"] is None

        # Case B: Equal non-zero attributions -> gini_coefficient == 0.0, degeneracy_rate == 0.0
        batch_equal = ExplanationBatch(np.array([[2.0, 2.0, 2.0]]))
        rep_equal = audit_coverage(batch_equal)
        assert rep_equal.is_assessed is True
        assert rep_equal.metrics["gini_coefficient"] == 0.0
        assert rep_equal.metrics["degeneracy_rate"] == 0.0
        assert rep_equal.metrics["nan_rate"] == 0.0
        assert rep_equal.metrics["inf_rate"] == 0.0


