"""Operational Coverage Auditor for xai-auditor."""

import math
from typing import Any, Dict, List, Optional
import numpy as np

from xai_auditor.core.batch import ExplanationBatch
from xai_auditor.core.exceptions import ValidationError
from xai_auditor.results.models import AuditReport, Finding, Severity


def _compute_gini(values: np.ndarray) -> float:
    """
    Compute Gini inequality coefficient across attribution magnitudes |a|.

    Parameters
    ----------
    values : np.ndarray
        1D array of finite attribution values.

    Returns
    -------
    float
        Gini coefficient in range [0.0, 1.0].
        0.0 indicates completely equal distribution of attribution magnitude.
        1.0 indicates concentration of all attribution magnitude in a single feature.
    """
    if len(values) <= 1:
        return 0.0

    magnitudes = np.abs(values)
    total = float(np.sum(magnitudes))
    if total <= 1e-15:
        # All zero attributions: no concentration difference
        return 0.0

    sorted_mags = np.sort(magnitudes)
    n = len(sorted_mags)
    index = np.arange(1, n + 1)
    # Standard discrete Gini formula: (2 * sum(i * y_i) / (n * sum(y))) - (n + 1) / n
    gini = (2.0 * np.sum(index * sorted_mags)) / (n * total) - (n + 1.0) / n
    return float(max(0.0, min(1.0, gini)))


def audit_coverage(
    batch: ExplanationBatch,
    zero_threshold: float = 1e-12,
    metadata: Optional[Dict[str, Any]] = None,
) -> AuditReport:
    """
    Audit operational coverage, completeness, and numerical integrity of explanations.

    Evaluates:
    - Feature Coverage Ratio (FCR): Proportion of evaluated entries with finite values.
    - Gini Sparsity: Inequality / concentration index across attribution magnitudes.
    - Numerical Integrity: Detects NaNs, +Infs, -Infs in evaluated entries.
    - Degeneracy: Detects degenerate all-zero evaluated attribution vectors among assessable instances.

    Respects `batch.evaluated_mask` so that intentionally unevaluated sparse features
    (e.g., in LIME explanations) are not counted as missing or numerical failures.

    Parameters
    ----------
    batch : ExplanationBatch
        Immutable batch of post-hoc feature attributions.
    zero_threshold : float
        Threshold below which absolute attribution is considered zero (default: 1e-12).
    metadata : Optional[Dict[str, Any]]
        Optional additional metadata to include in the report.

    Returns
    -------
    AuditReport
        Structured audit report containing coverage metrics and findings.

    Raises
    ------
    ValidationError
        If batch is not a valid ExplanationBatch instance or zero_threshold is invalid.
    """
    if not isinstance(batch, ExplanationBatch):
        raise ValidationError(
            f"Expected ExplanationBatch instance, got '{type(batch).__name__}'."
        )

    if (
        isinstance(zero_threshold, (bool, np.bool_))
        or not isinstance(zero_threshold, (int, float, np.integer, np.floating))
    ):
        raise ValidationError(
            f"zero_threshold must be a finite non-negative number >= 0, got {zero_threshold!r} ({type(zero_threshold).__name__})."
        )
    zero_threshold = float(zero_threshold)
    if not math.isfinite(zero_threshold) or zero_threshold < 0.0:
        raise ValidationError(
            f"zero_threshold must be a finite non-negative number >= 0, got {zero_threshold}."
        )

    n_instances, n_features = batch.shape
    values = batch.values
    mask = batch.evaluated_mask

    if mask is None:
        # Dense explanation: all features are evaluated
        eval_mask = np.ones((n_instances, n_features), dtype=bool)
    else:
        eval_mask = mask

    total_evaluated_entries = int(np.sum(eval_mask))

    # 1. Numerical Integrity Checks (Evaluated entries only)
    evaluated_values = values[eval_mask]

    if total_evaluated_entries == 0:
        nan_count = 0
        pos_inf_count = 0
        neg_inf_count = 0
        finite_evaluated_count = 0
        fcr: Optional[float] = None
    else:
        nan_mask = np.isnan(evaluated_values)
        pos_inf_mask = np.isposinf(evaluated_values)
        neg_inf_mask = np.isneginf(evaluated_values)

        nan_count = int(np.sum(nan_mask))
        pos_inf_count = int(np.sum(pos_inf_mask))
        neg_inf_count = int(np.sum(neg_inf_mask))

        finite_mask = np.isfinite(evaluated_values)
        finite_evaluated_count = int(np.sum(finite_mask))
        fcr = float(finite_evaluated_count / total_evaluated_entries)

    inf_count = pos_inf_count + neg_inf_count
    nan_rate: Optional[float] = (
        float(nan_count / total_evaluated_entries) if total_evaluated_entries > 0 else None
    )
    inf_rate: Optional[float] = (
        float(inf_count / total_evaluated_entries) if total_evaluated_entries > 0 else None
    )

    # 2. Per-instance metrics
    per_instance_fcr: List[Optional[float]] = []
    per_instance_gini: List[Optional[float]] = []
    per_instance_evaluated_count: List[int] = []
    degenerate_instance_indices: List[int] = []
    zero_vector_instance_indices: List[int] = []
    instances_with_zero_attributions: List[int] = []
    empty_evaluation_instances: List[int] = []
    assessable_instance_count = 0
    valid_gini_values: List[float] = []

    for i in range(n_instances):
        inst_mask = eval_mask[i]
        inst_eval_count = int(np.sum(inst_mask))
        per_instance_evaluated_count.append(inst_eval_count)

        if inst_eval_count == 0:
            # Empty evaluation: unassessed instance, undefined FCR and Gini
            empty_evaluation_instances.append(i)
            per_instance_fcr.append(None)
            per_instance_gini.append(None)
            continue

        assessable_instance_count += 1
        inst_eval_vals = values[i, inst_mask]
        inst_finite_mask = np.isfinite(inst_eval_vals)
        inst_finite_count = int(np.sum(inst_finite_mask))

        inst_fcr = float(inst_finite_count / inst_eval_count)
        per_instance_fcr.append(inst_fcr)

        finite_vals = inst_eval_vals[inst_finite_mask]
        if len(finite_vals) == 0:
            # Entirely non-finite evaluated values: Gini cannot be computed
            per_instance_gini.append(None)
            continue

        # Gini calculation on finite evaluated values
        gini = _compute_gini(finite_vals)
        per_instance_gini.append(gini)
        valid_gini_values.append(gini)

        # Degeneracy check:
        # An evaluated attribution vector is degenerate when ALL its finite evaluated
        # attribution values are zero within zero_threshold.
        # Equal non-zero attribution values are NOT classified as degenerate.
        magnitudes = np.abs(finite_vals)
        all_zero = bool(np.all(magnitudes <= zero_threshold))
        has_zeros = bool(np.any(magnitudes <= zero_threshold))

        if has_zeros:
            instances_with_zero_attributions.append(i)

        if all_zero:
            zero_vector_instance_indices.append(i)
            degenerate_instance_indices.append(i)

    # Gini aggregation: mean across instances with at least one finite evaluated value
    mean_gini: Optional[float] = (
        float(np.mean(valid_gini_values)) if len(valid_gini_values) > 0 else None
    )

    degenerate_count = len(degenerate_instance_indices)
    # Degeneracy rate uses only assessable instances (instances with >= 1 evaluated feature)
    degeneracy_rate: Optional[float] = (
        float(degenerate_count / assessable_instance_count)
        if assessable_instance_count > 0
        else None
    )

    # 3. Assemble Metrics Dictionary
    metrics: Dict[str, Any] = {
        "feature_coverage_ratio": fcr,
        "gini_coefficient": mean_gini,
        "n_instances": n_instances,
        "n_features": n_features,
        "assessable_instance_count": assessable_instance_count,
        "total_evaluated_entries": total_evaluated_entries,
        "finite_evaluated_entries": finite_evaluated_count,
        "nan_count": nan_count,
        "nan_rate": nan_rate,
        "pos_inf_count": pos_inf_count,
        "neg_inf_count": neg_inf_count,
        "inf_count": inf_count,
        "inf_rate": inf_rate,
        "degenerate_instance_count": degenerate_count,
        "degeneracy_rate": degeneracy_rate,
        "all_zero_instance_count": len(zero_vector_instance_indices),
        "instances_with_zero_attributions_count": len(instances_with_zero_attributions),
        "empty_evaluation_instances_count": len(empty_evaluation_instances),
        "per_instance_fcr": per_instance_fcr,
        "per_instance_gini": per_instance_gini,
        "per_instance_evaluated_count": per_instance_evaluated_count,
    }

    # 4. Generate Structured Findings
    findings: List[Finding] = []

    # Finding: NaNs in evaluated entries
    if nan_count > 0:
        findings.append(
            Finding(
                dimension="coverage",
                severity=Severity.CRITICAL,
                title="NaN Values Detected in Evaluated Attributions",
                description=(
                    f"Detected {nan_count} NaN value(s) across {total_evaluated_entries} evaluated attribution entries "
                    f"({nan_rate:.2%} NaN rate). Missing numerical values undermine explanation validity."
                ),
                metric_name="nan_count",
                metric_value=float(nan_count),
                details={"nan_count": nan_count, "nan_rate": nan_rate},
            )
        )

    # Finding: Infs in evaluated entries
    if inf_count > 0:
        findings.append(
            Finding(
                dimension="coverage",
                severity=Severity.CRITICAL,
                title="Infinite Values Detected in Evaluated Attributions",
                description=(
                    f"Detected {inf_count} infinite value(s) ({pos_inf_count} positive, {neg_inf_count} negative) "
                    f"across {total_evaluated_entries} evaluated attribution entries ({inf_rate:.2%} Inf rate). "
                    f"Non-finite attributions indicate numerical overflow or corrupted calculations."
                ),
                metric_name="inf_count",
                metric_value=float(inf_count),
                details={
                    "inf_count": inf_count,
                    "pos_inf_count": pos_inf_count,
                    "neg_inf_count": neg_inf_count,
                    "inf_rate": inf_rate,
                },
            )
        )

    # Finding: FCR coverage shortfall
    if fcr is not None and fcr < 1.0 and (nan_count == 0 and inf_count == 0):
        findings.append(
            Finding(
                dimension="coverage",
                severity=Severity.HIGH,
                title="Incomplete Feature Coverage Ratio",
                description=(
                    f"Feature Coverage Ratio is {fcr:.2%}. {total_evaluated_entries - finite_evaluated_count} "
                    f"evaluated entries lack finite numerical attribution."
                ),
                metric_name="feature_coverage_ratio",
                metric_value=fcr,
                details={"fcr": fcr, "finite_count": finite_evaluated_count, "total_eval": total_evaluated_entries},
            )
        )

    # Finding: Degenerate attribution vectors
    if degenerate_count > 0:
        deg_rate_str = f"{degeneracy_rate:.2%}" if degeneracy_rate is not None else "N/A"
        findings.append(
            Finding(
                dimension="coverage",
                severity=Severity.HIGH,
                title="Degenerate Attribution Vectors Identified",
                description=(
                    f"Identified {degenerate_count} assessable instance(s) with degenerate attribution vectors "
                    f"({deg_rate_str} degeneracy rate among assessable instances). These consist of all-zero vectors "
                    f"within zero threshold ({zero_threshold}) that offer no explanatory value."
                ),
                metric_name="degenerate_instance_count",
                metric_value=float(degenerate_count),
                details={
                    "degenerate_instances": degenerate_instance_indices,
                    "all_zero_instances": zero_vector_instance_indices,
                    "degeneracy_rate": degeneracy_rate,
                    "assessable_instance_count": assessable_instance_count,
                },
            )
        )

    # Finding: Empty evaluations (instances with 0 evaluated features)
    if empty_evaluation_instances:
        findings.append(
            Finding(
                dimension="coverage",
                severity=Severity.INFO,
                title="Instances With Zero Evaluated Features",
                description=(
                    f"{len(empty_evaluation_instances)} instance(s) have completely empty evaluation sets "
                    f"(evaluated_mask is False for all features). These instances are unassessed and excluded "
                    f"from degeneracy calculation."
                ),
                metric_name="empty_evaluation_instances_count",
                metric_value=float(len(empty_evaluation_instances)),
                details={"empty_instance_indices": empty_evaluation_instances},
            )
        )

    # Finding: Zero attributions diagnostic context
    if instances_with_zero_attributions and not zero_vector_instance_indices:
        findings.append(
            Finding(
                dimension="coverage",
                severity=Severity.INFO,
                title="Zero Attribution Features Observed",
                description=(
                    f"{len(instances_with_zero_attributions)} instance(s) contain one or more features with "
                    f"attributions within the zero threshold (<= {zero_threshold}). This is a diagnostic observation "
                    f"indicating uninformative or inactive features."
                ),
                metric_name="instances_with_zero_attributions_count",
                metric_value=float(len(instances_with_zero_attributions)),
                details={"zero_threshold": zero_threshold},
            )
        )

    # Finding: Gini concentration context
    if mean_gini is not None:
        findings.append(
            Finding(
                dimension="coverage",
                severity=Severity.INFO,
                title="Attribution Concentration (Gini Coefficient)",
                description=(
                    f"Mean Gini coefficient across eligible instances is {mean_gini:.3f}. The Gini coefficient measures "
                    f"the inequality/concentration of attribution magnitudes across features (0 = equal magnitude across "
                    f"features, 1 = maximum concentration in a single feature). It reflects explanation sparsity, not "
                    f"directly explanation quality."
                ),
                metric_name="gini_coefficient",
                metric_value=mean_gini,
                details={"mean_gini": mean_gini, "eligible_instances": len(valid_gini_values)},
            )
        )

    report_meta = dict(batch.metadata)
    if metadata:
        report_meta.update(metadata)

    is_assessed = total_evaluated_entries > 0

    return AuditReport(
        dimension="coverage",
        metrics=metrics,
        findings=findings,
        is_assessed=is_assessed,
        score=None,  # Scoring is deferred/unapproved
        metadata=report_meta,
    )
