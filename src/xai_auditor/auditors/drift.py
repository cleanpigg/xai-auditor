"""
Drift Auditor for xai-auditor v1.0.0.

Evaluates distributional drift in post-hoc feature attributions between a reference
ExplanationBatch and a comparison ExplanationBatch using:
- Reference-anchored decile Population Stability Index (PSI) with eps=1e-4 probability
  floor smoothing followed by renormalization to sum to 1.0
- One-dimensional Wasserstein-1 distance and reference-standardized Wasserstein distance
- Reference-scaled multivariate Energy Distance using the square-root metric convention
  sqrt(max(0, 2 * E||X - Y|| - E||X - X'|| - E||Y - Y'||)) (supplementary diagnostic only)
- Separate global feature-importance ranking comparison (distinct from distributional drift)

Composite scoring is deferred (score=None) unless an empirically calibrated weighting
formula is established, consistent with Coverage, Consistency, Fidelity, and Stability.
"""

import math
from typing import Any, Dict, List, Optional, Tuple
import numpy as np
from scipy.spatial.distance import cdist
from scipy.stats import rankdata, wasserstein_distance

from xai_auditor.auditors.consistency import _compute_spearman
from xai_auditor.core.batch import ExplanationBatch
from xai_auditor.core.exceptions import (
    ShapeMismatchError,
    ValidationError,
)
from xai_auditor.results.models import AuditReport, Finding, Severity


def _build_reference_bin_edges(
    ref_vals: np.ndarray,
    n_bins: int = 10,
    zero_threshold: float = 1e-12,
) -> Optional[np.ndarray]:
    """
    Construct strictly increasing bin edges anchored to the reference distribution.

    Strategy:
    1. Constant reference (`unique_vals.size <= 1` or range <= `zero_threshold`):
       Returns `None` (handled separately via exact point-mass comparison).
    2. Naturally low-cardinality reference (`unique_vals.size <= n_bins`):
       Uses midpoints between all sorted unique reference values so every distinct
       value occupies its own bin (`n_eff_bins == unique_vals.size`).
    3. Multi-valued reference (`unique_vals.size > n_bins`):
       Computes `n_bins` quantile boundaries from `ref_vals` and deduplicates
       interior edges strictly inside `(min_r, max_r)`. If >= 1/n_bins of reference
       values are tied at `min_r` or `max_r` (so an interior quantile lands on a
       boundary), the boundary point mass is isolated via the adjacent unique-value
       midpoint. If fewer than `max(1, (n_bins - 1) // 2)` interior edges survive
       quantile deduplication (substantial tie collapse), surviving quantile edges
       are deliberately supplemented with evenly spaced unique-value midpoints up to
       `n_bins - 1` interior edges so binning does not collapse into 1-2 coarse bins.
    """
    unique_vals = np.unique(ref_vals)
    if unique_vals.size <= 1 or float(unique_vals[-1] - unique_vals[0]) <= zero_threshold:
        return None

    if unique_vals.size <= n_bins:
        # Naturally low-cardinality / discrete support: split at midpoints between sorted unique values
        midpoints = 0.5 * (unique_vals[:-1] + unique_vals[1:])
        valid_mids = []
        for m in midpoints:
            m_val = float(m)
            if not valid_mids or m_val > valid_mids[-1] + zero_threshold:
                valid_mids.append(m_val)
        if not valid_mids:
            return None
        return np.concatenate(([-np.inf], np.asarray(valid_mids, dtype=np.float64), [np.inf]))

    quantiles = np.linspace(0.0, 1.0, n_bins + 1)
    raw_edges = np.quantile(ref_vals, quantiles)

    # Deduplicate interior quantile boundaries strictly inside (min(ref), max(ref))
    min_r = float(unique_vals[0])
    max_r = float(unique_vals[-1])
    interior: List[float] = []
    for edge in raw_edges[1:-1]:
        e_val = float(edge)
        if e_val > min_r + zero_threshold and e_val < max_r - zero_threshold:
            if not interior or e_val > interior[-1] + zero_threshold:
                interior.append(e_val)

    # Isolate boundary point masses if interior quantiles collapsed onto min_r or max_r
    if float(raw_edges[1]) <= min_r + zero_threshold:
        low_mid = float(0.5 * (unique_vals[0] + unique_vals[1]))
        if low_mid > min_r + zero_threshold and low_mid < max_r - zero_threshold:
            if all(abs(low_mid - e) > zero_threshold for e in interior):
                interior.append(low_mid)
                interior.sort()

    if float(raw_edges[-2]) >= max_r - zero_threshold:
        high_mid = float(0.5 * (unique_vals[-2] + unique_vals[-1]))
        if high_mid > min_r + zero_threshold and high_mid < max_r - zero_threshold:
            if all(abs(high_mid - e) > zero_threshold for e in interior):
                interior.append(high_mid)
                interior.sort()

    # Deliberate fallback when substantial quantile tie collapse reduces interior edges
    # well below requested resolution (fewer than half of target interior edges survive)
    min_target_interior = max(1, (n_bins - 1) // 2)
    if len(interior) < min_target_interior:
        midpoints = 0.5 * (unique_vals[:-1] + unique_vals[1:])
        eligible_mids = [
            float(m)
            for m in midpoints
            if float(m) > min_r + zero_threshold
            and float(m) < max_r - zero_threshold
            and all(abs(float(m) - e) > zero_threshold for e in interior)
        ]
        needed = (n_bins - 1) - len(interior)
        if needed > 0 and eligible_mids:
            if len(eligible_mids) <= needed:
                sampled = eligible_mids
            else:
                sampled_idx = np.unique(
                    np.linspace(0, len(eligible_mids) - 1, needed, dtype=int)
                )
                sampled = [eligible_mids[idx] for idx in sampled_idx]
            interior = sorted(interior + sampled)

    # Final strict-monotonicity filter by zero_threshold
    cleaned_interior: List[float] = []
    for e_val in interior:
        if e_val > min_r + zero_threshold and e_val < max_r - zero_threshold:
            if not cleaned_interior or e_val > cleaned_interior[-1] + zero_threshold:
                cleaned_interior.append(e_val)

    return np.concatenate(([-np.inf], np.asarray(cleaned_interior, dtype=np.float64), [np.inf]))


def _compute_feature_psi(
    ref_vals: np.ndarray,
    comp_vals: np.ndarray,
    n_bins: int = 10,
    eps: float = 1e-4,
    zero_threshold: float = 1e-12,
) -> Tuple[float, int]:
    """
    Compute reference-anchored quantile PSI for a single feature.

    Applies probability floor `eps` to empirical bin proportions and renormalizes
    both reference and comparison probability vectors to sum to exactly 1.0.

    Returns
    -------
    Tuple[float, int]
        (psi_value, n_effective_bins)
    """
    n_ref = len(ref_vals)
    n_comp = len(comp_vals)

    edges = _build_reference_bin_edges(ref_vals, n_bins=n_bins, zero_threshold=zero_threshold)

    if edges is None:
        # Constant reference distribution at c = ref_vals[0]
        c_val = float(ref_vals[0])
        comp_at_c = int(np.sum(np.abs(comp_vals - c_val) <= zero_threshold))
        comp_off_c = n_comp - comp_at_c
        if comp_off_c == 0:
            return 0.0, 1

        # Exact 2-bin support: {== c, != c} floored at eps and renormalized to sum to 1.0
        ref_counts = np.array([n_ref, 0], dtype=np.float64)
        comp_counts = np.array([comp_at_c, comp_off_c], dtype=np.float64)
        pct_ref = np.maximum(eps, ref_counts / float(n_ref))
        pct_ref = pct_ref / float(np.sum(pct_ref))
        pct_comp = np.maximum(eps, comp_counts / float(n_comp))
        pct_comp = pct_comp / float(np.sum(pct_comp))
        psi = float(np.sum((pct_comp - pct_ref) * np.log(pct_comp / pct_ref)))
        return max(0.0, psi), 2

    # Assign observations to half-open intervals [edge_b, edge_{b+1}) (rightmost covers +inf)
    # np.histogram includes the rightmost finite edge cleanly when outer bounds are +/-inf
    ref_counts, _ = np.histogram(ref_vals, bins=edges)
    comp_counts, _ = np.histogram(comp_vals, bins=edges)

    pct_ref = np.maximum(eps, ref_counts.astype(np.float64) / float(n_ref))
    pct_ref = pct_ref / float(np.sum(pct_ref))
    pct_comp = np.maximum(eps, comp_counts.astype(np.float64) / float(n_comp))
    pct_comp = pct_comp / float(np.sum(pct_comp))

    psi = float(np.sum((pct_comp - pct_ref) * np.log(pct_comp / pct_ref)))
    return max(0.0, psi), int(len(edges) - 1)


def _compute_multivariate_energy_distance(
    ref_matrix: np.ndarray,
    comp_matrix: np.ndarray,
    zero_threshold: float = 1e-12,
) -> float:
    """
    Compute reference-scaled multivariate Energy Distance between complete attribution matrices.

    Reports the square-root Energy Distance convention (Szekely-Rizzo metric):
        E_dist(X, Y) = sqrt(max(0, 2 * E||X - Y||_2 - E||X - X'||_2 - E||Y - Y'||_2))
    estimated via the empirical V-statistic over Euclidean distances after scaling
    each feature coordinate by the reference sample standard deviation (ddof=1;
    falling back to scale 1.0 when reference variance is zero).
    """
    ref_std = np.std(ref_matrix, axis=0, ddof=1)
    scale = np.where(ref_std > zero_threshold, ref_std, 1.0)

    ref_scaled = ref_matrix / scale
    comp_scaled = comp_matrix / scale

    e_xy = float(np.mean(cdist(comp_scaled, ref_scaled, metric="euclidean")))
    e_xx = float(np.mean(cdist(comp_scaled, comp_scaled, metric="euclidean")))
    e_yy = float(np.mean(cdist(ref_scaled, ref_scaled, metric="euclidean")))

    d_sq = 2.0 * e_xy - e_xx - e_yy
    return float(math.sqrt(max(0.0, d_sq)))


def audit_drift(
    reference_batch: ExplanationBatch,
    comparison_batch: ExplanationBatch,
    n_bins: int = 10,
    eps: float = 1e-4,
    min_samples: int = 2,
    zero_threshold: float = 1e-12,
    metadata: Optional[Dict[str, Any]] = None,
) -> AuditReport:
    """
    Audit distributional drift in post-hoc feature attributions between a reference
    and a comparison ExplanationBatch.

    Evaluates:
    - Population Stability Index (PSI): Reference-anchored quantile binning (default 10 deciles)
      with probability floor `eps=1e-4` followed by renormalization so bin probabilities sum to 1.0.
    - Wasserstein-1 Distance: Exact 1D Earth Mover's distance (`scipy.stats.wasserstein_distance`)
      and reference-standardized Wasserstein distance (`W_1 / sigma_ref`, ddof=1).
    - Multivariate Energy Distance: Square-root Energy Distance convention
      `sqrt(max(0, 2 * E||X - Y|| - E||X - X'|| - E||Y - Y'||))` on reference-std-scaled
      complete rows (diagnostic-only; does not contribute to any primary score).
    - Global Importance Ranking Comparison: Evaluates whether mean |attribution| rankings
      changed between reference and comparison, reported separately from distributional drift.

    Note on scoring: Composite numerical scoring (`score`) is deferred (`None`) because
    combining unbounded PSI and standardized Wasserstein metrics into [0, 100] requires
    uncalibrated weights and saturation thresholds.

    Parameters
    ----------
    reference_batch : ExplanationBatch
        Baseline / reference explanation batch.
    comparison_batch : ExplanationBatch
        Current / comparison explanation batch.
    n_bins : int
        Target number of reference-anchored quantile bins for PSI (default: 10 deciles).
    eps : float
        Probability smoothing floor for PSI bins (default: 1e-4).
    min_samples : int
        Minimum number of finite evaluated observations required per feature in both
        batches to compute distributional drift metrics (default: 2).
    zero_threshold : float
        Threshold below which reference standard deviation or differences are treated
        as zero (default: 1e-12).
    metadata : Optional[Dict[str, Any]]
        Optional additional run metadata dictionary.

    Returns
    -------
    AuditReport
        Structured drift audit report with per-feature and aggregate metrics and findings.
    """
    # 1. Validate inputs
    if not isinstance(reference_batch, ExplanationBatch):
        raise ValidationError(
            f"reference_batch must be an ExplanationBatch instance, got '{type(reference_batch).__name__}'."
        )
    if not isinstance(comparison_batch, ExplanationBatch):
        raise ValidationError(
            f"comparison_batch must be an ExplanationBatch instance, got '{type(comparison_batch).__name__}'."
        )

    if isinstance(n_bins, bool) or not isinstance(n_bins, (int, np.integer)) or int(n_bins) < 2:
        raise ValidationError(f"n_bins must be an integer >= 2, got {n_bins}.")
    n_bins = int(n_bins)

    if (
        isinstance(eps, bool)
        or not isinstance(eps, (int, float, np.floating, np.integer))
        or not np.isfinite(float(eps))
        or not (0.0 < float(eps) < 0.5)
    ):
        raise ValidationError(f"eps must be a finite float strictly in (0.0, 0.5), got {eps}.")
    eps = float(eps)

    if isinstance(min_samples, bool) or not isinstance(min_samples, (int, np.integer)) or int(min_samples) < 2:
        raise ValidationError(f"min_samples must be an integer >= 2, got {min_samples}.")
    min_samples = int(min_samples)

    if (
        isinstance(zero_threshold, bool)
        or not isinstance(zero_threshold, (int, float, np.floating, np.integer))
        or not np.isfinite(float(zero_threshold))
        or float(zero_threshold) < 0.0
    ):
        raise ValidationError(
            f"zero_threshold must be a finite non-negative number >= 0, got {zero_threshold}."
        )
    zero_threshold = float(zero_threshold)

    # 2. Validate shapes, feature sets, and target_class consistency
    if reference_batch.n_features != comparison_batch.n_features:
        raise ShapeMismatchError(
            f"Feature count mismatch: reference_batch has {reference_batch.n_features} features, "
            f"comparison_batch has {comparison_batch.n_features} features."
        )

    if set(reference_batch.feature_names) != set(comparison_batch.feature_names):
        missing_in_comp = sorted(set(reference_batch.feature_names) - set(comparison_batch.feature_names))
        unexpected_in_comp = sorted(set(comparison_batch.feature_names) - set(reference_batch.feature_names))
        raise ValidationError(
            f"Feature names mismatch between reference_batch and comparison_batch "
            f"(missing in comparison: {missing_in_comp}, unexpected in comparison: {unexpected_in_comp})."
        )

    if (
        reference_batch.target_class is not None
        and comparison_batch.target_class is not None
        and int(reference_batch.target_class) != int(comparison_batch.target_class)
    ):
        raise ValidationError(
            f"Target class mismatch: reference_batch has target_class={reference_batch.target_class}, "
            f"comparison_batch has target_class={comparison_batch.target_class}."
        )

    # 3. Align comparison batch columns to reference_batch.feature_names
    canonical_names = reference_batch.feature_names
    n_features = len(canonical_names)

    ref_values = reference_batch.values
    ref_eval_mask = (
        reference_batch.evaluated_mask
        if reference_batch.evaluated_mask is not None
        else np.ones(reference_batch.shape, dtype=bool)
    )

    if comparison_batch.feature_names != canonical_names:
        order = [comparison_batch.feature_names.index(fn) for fn in canonical_names]
        comp_values = comparison_batch.values[:, order]
        comp_eval_mask = (
            comparison_batch.evaluated_mask[:, order]
            if comparison_batch.evaluated_mask is not None
            else np.ones(comparison_batch.shape, dtype=bool)
        )
        was_realigned = True
    else:
        comp_values = comparison_batch.values
        comp_eval_mask = (
            comparison_batch.evaluated_mask
            if comparison_batch.evaluated_mask is not None
            else np.ones(comparison_batch.shape, dtype=bool)
        )
        was_realigned = False

    # 4. Count non-finite entries ONLY in evaluated cells (masked-out NaNs are ignored)
    ref_eval_entries = ref_values[ref_eval_mask]
    comp_eval_entries = comp_values[comp_eval_mask]
    ref_nonfinite_count = int(np.sum(~np.isfinite(ref_eval_entries))) if ref_eval_entries.size > 0 else 0
    comp_nonfinite_count = int(np.sum(~np.isfinite(comp_eval_entries))) if comp_eval_entries.size > 0 else 0

    # 5. Per-feature PSI, Wasserstein-1, and Standardized Wasserstein
    feature_psi: Dict[str, Optional[float]] = {}
    feature_wasserstein_1d: Dict[str, Optional[float]] = {}
    feature_standardized_wasserstein: Dict[str, Optional[float]] = {}
    feature_reference_std: Dict[str, Optional[float]] = {}
    feature_effective_bins: Dict[str, Optional[int]] = {}
    feature_valid_counts: Dict[str, Dict[str, int]] = {}

    assessable_psi_values: List[float] = []
    assessable_w1_values: List[float] = []
    assessable_std_w_values: List[float] = []

    insufficient_data_features: List[str] = []
    zero_variance_features: List[str] = []
    undefined_std_w_features: List[str] = []
    low_bin_resolution_features: List[str] = []
    low_sample_bin_resolution_features: List[str] = []
    tied_quantile_bin_resolution_features: List[str] = []
    low_cardinality_features: List[str] = []

    ref_mean_abs_map: Dict[str, float] = {}
    comp_mean_abs_map: Dict[str, float] = {}

    for j, feat_name in enumerate(canonical_names):
        ref_valid_mask_j = ref_eval_mask[:, j] & np.isfinite(ref_values[:, j])
        comp_valid_mask_j = comp_eval_mask[:, j] & np.isfinite(comp_values[:, j])

        ref_valid_j = ref_values[ref_valid_mask_j, j].astype(np.float64)
        comp_valid_j = comp_values[comp_valid_mask_j, j].astype(np.float64)

        n_r = int(ref_valid_j.size)
        n_c = int(comp_valid_j.size)
        feature_valid_counts[feat_name] = {"reference": n_r, "comparison": n_c}

        if n_r < min_samples or n_c < min_samples:
            feature_psi[feat_name] = None
            feature_wasserstein_1d[feat_name] = None
            feature_standardized_wasserstein[feat_name] = None
            feature_reference_std[feat_name] = None
            feature_effective_bins[feat_name] = None
            insufficient_data_features.append(feat_name)
            continue

        ref_mean_abs_map[feat_name] = float(np.mean(np.abs(ref_valid_j)))
        comp_mean_abs_map[feat_name] = float(np.mean(np.abs(comp_valid_j)))

        # Reference-anchored quantile PSI
        psi_j, n_eff_bins = _compute_feature_psi(
            ref_valid_j,
            comp_valid_j,
            n_bins=n_bins,
            eps=eps,
            zero_threshold=zero_threshold,
        )
        feature_psi[feat_name] = psi_j
        feature_effective_bins[feat_name] = n_eff_bins
        assessable_psi_values.append(psi_j)

        n_unique_ref = int(np.unique(ref_valid_j).size)
        ref_range_j = float(np.max(ref_valid_j) - np.min(ref_valid_j))
        is_constant_ref = n_unique_ref <= 1 or ref_range_j <= zero_threshold

        if n_r >= n_bins and not is_constant_ref and n_unique_ref <= n_bins:
            low_cardinality_features.append(feat_name)

        if n_eff_bins < n_bins:
            low_bin_resolution_features.append(feat_name)
            if n_r < n_bins:
                low_sample_bin_resolution_features.append(feat_name)
            elif not is_constant_ref and n_unique_ref > n_bins:
                tied_quantile_bin_resolution_features.append(feat_name)

        # Exact 1D Wasserstein-1 distance
        w1_j = float(wasserstein_distance(ref_valid_j, comp_valid_j))
        feature_wasserstein_1d[feat_name] = w1_j
        assessable_w1_values.append(w1_j)

        # Reference dispersion (ddof=1) & standardized Wasserstein
        ref_std_j = float(np.std(ref_valid_j, ddof=1))
        feature_reference_std[feat_name] = ref_std_j

        if ref_std_j <= zero_threshold:
            zero_variance_features.append(feat_name)
            if w1_j <= zero_threshold:
                # Identical constant distributions -> 0.0 standardized shift
                std_w_j: Optional[float] = 0.0
                assessable_std_w_values.append(0.0)
            else:
                # Shifted comparison away from zero-variance reference -> W_1 / 0 is undefined
                std_w_j = None
                undefined_std_w_features.append(feat_name)
        else:
            std_w_j = float(w1_j / ref_std_j)
            assessable_std_w_values.append(std_w_j)

        feature_standardized_wasserstein[feat_name] = std_w_j

    # 6. Multivariate Energy Distance diagnostic (complete evaluated finite rows only)
    ref_complete_rows_mask = np.all(ref_eval_mask & np.isfinite(ref_values), axis=1)
    comp_complete_rows_mask = np.all(comp_eval_mask & np.isfinite(comp_values), axis=1)

    ref_complete = ref_values[ref_complete_rows_mask].astype(np.float64)
    comp_complete = comp_values[comp_complete_rows_mask].astype(np.float64)

    n_complete_ref = int(ref_complete.shape[0])
    n_complete_comp = int(comp_complete.shape[0])

    if n_complete_ref >= min_samples and n_complete_comp >= min_samples:
        multivariate_energy_dist: Optional[float] = _compute_multivariate_energy_distance(
            ref_complete,
            comp_complete,
            zero_threshold=zero_threshold,
        )
    else:
        multivariate_energy_dist = None

    # 7. Global Importance Ranking Comparison (separate from distributional drift)
    common_ranked_features = [f for f in canonical_names if f in ref_mean_abs_map and f in comp_mean_abs_map]
    if common_ranked_features:
        top_ref = sorted(common_ranked_features, key=lambda f: (-ref_mean_abs_map[f], f))[0]
        top_comp = sorted(common_ranked_features, key=lambda f: (-comp_mean_abs_map[f], f))[0]
        top_feature_changed: Optional[bool] = (top_ref != top_comp)
    else:
        top_ref = None
        top_comp = None
        top_feature_changed = None

    if len(common_ranked_features) >= 2:
        mags_ref = np.array([ref_mean_abs_map[f] for f in common_ranked_features], dtype=np.float64)
        mags_comp = np.array([comp_mean_abs_map[f] for f in common_ranked_features], dtype=np.float64)
        ranks_ref = rankdata(-mags_ref, method="average")
        ranks_comp = rankdata(-mags_comp, method="average")
        importance_ranking_spearman = _compute_spearman(ranks_ref, ranks_comp)
    else:
        importance_ranking_spearman = None

    # 8. Aggregate metrics
    assessable_features_count = n_features - len(insufficient_data_features)
    is_assessed = assessable_features_count > 0

    mean_psi: Optional[float] = float(np.mean(assessable_psi_values)) if assessable_psi_values else None
    max_psi: Optional[float] = float(np.max(assessable_psi_values)) if assessable_psi_values else None
    mean_w1: Optional[float] = float(np.mean(assessable_w1_values)) if assessable_w1_values else None
    max_w1: Optional[float] = float(np.max(assessable_w1_values)) if assessable_w1_values else None
    mean_std_w: Optional[float] = float(np.mean(assessable_std_w_values)) if assessable_std_w_values else None
    max_std_w: Optional[float] = float(np.max(assessable_std_w_values)) if assessable_std_w_values else None

    effective_target_class = (
        reference_batch.target_class
        if reference_batch.target_class is not None
        else comparison_batch.target_class
    )

    metrics: Dict[str, Any] = {
        "mean_psi": mean_psi,
        "max_psi": max_psi,
        "mean_wasserstein_1d": mean_w1,
        "max_wasserstein_1d": max_w1,
        "mean_standardized_wasserstein": mean_std_w,
        "max_standardized_wasserstein": max_std_w,
        "multivariate_energy_distance": multivariate_energy_dist,
        "feature_psi": feature_psi,
        "feature_wasserstein_1d": feature_wasserstein_1d,
        "feature_standardized_wasserstein": feature_standardized_wasserstein,
        "feature_reference_std": feature_reference_std,
        "feature_effective_bins": feature_effective_bins,
        "feature_valid_counts": feature_valid_counts,
        "n_features": n_features,
        "assessable_features_count": assessable_features_count,
        "insufficient_data_features_count": len(insufficient_data_features),
        "insufficient_data_features": insufficient_data_features,
        "zero_variance_features": zero_variance_features,
        "undefined_standardized_wasserstein_features": undefined_std_w_features,
        "low_bin_resolution_features": low_bin_resolution_features,
        "low_sample_bin_resolution_features": low_sample_bin_resolution_features,
        "tied_quantile_bin_resolution_features": tied_quantile_bin_resolution_features,
        "low_cardinality_features": low_cardinality_features,
        "reference_samples": reference_batch.n_instances,
        "comparison_samples": comparison_batch.n_instances,
        "energy_complete_reference_samples": n_complete_ref,
        "energy_complete_comparison_samples": n_complete_comp,
        "energy_distance_convention": "square_root",
        "reference_nonfinite_evaluated_count": ref_nonfinite_count,
        "comparison_nonfinite_evaluated_count": comp_nonfinite_count,
        "feature_names": canonical_names,
        "features_realigned": was_realigned,
        "importance_ranking_spearman": importance_ranking_spearman,
        "top_importance_feature_reference": top_ref,
        "top_importance_feature_comparison": top_comp,
        "top_importance_feature_changed": top_feature_changed,
        "n_bins": n_bins,
        "eps": eps,
        "min_samples": min_samples,
        "zero_threshold": zero_threshold,
        "target_class": effective_target_class,
    }

    # 9. Diagnostic Findings (no arbitrary threshold classifications)
    findings: List[Finding] = []

    if ref_nonfinite_count > 0 or comp_nonfinite_count > 0:
        findings.append(
            Finding(
                dimension="drift",
                severity=Severity.CRITICAL,
                title="Non-Finite Values Detected in Evaluated Attributions",
                description=(
                    f"Detected non-finite values in evaluated attribution entries "
                    f"(reference: {ref_nonfinite_count}, comparison: {comp_nonfinite_count}). "
                    f"Non-finite entries were excluded from distributional drift computations."
                ),
                metric_name="reference_nonfinite_evaluated_count",
                metric_value=float(ref_nonfinite_count + comp_nonfinite_count),
                details={
                    "reference_nonfinite_evaluated_count": ref_nonfinite_count,
                    "comparison_nonfinite_evaluated_count": comp_nonfinite_count,
                },
            )
        )

    if not is_assessed:
        findings.append(
            Finding(
                dimension="drift",
                severity=Severity.INFO,
                title="Insufficient Data for Attribution Drift Assessment",
                description=(
                    f"None of the {n_features} feature(s) had at least min_samples={min_samples} finite evaluated "
                    f"observations in both reference and comparison batches. Distributional drift metrics and score "
                    f"are unavailable (None)."
                ),
                metric_name="assessable_features_count",
                metric_value=0.0,
                details={
                    "min_samples": min_samples,
                    "insufficient_data_features": insufficient_data_features,
                },
            )
        )
    else:
        # PSI diagnostic
        top_psi_feat = max(
            (f for f, v in feature_psi.items() if v is not None),
            key=lambda f: float(feature_psi[f]),  # type: ignore[arg-type]
        )
        findings.append(
            Finding(
                dimension="drift",
                severity=Severity.INFO,
                title="Population Stability Index (PSI) Evaluated",
                description=(
                    f"Mean reference-anchored quantile PSI across {assessable_features_count} assessable feature(s) "
                    f"is {mean_psi:.4f} (max: {max_psi:.4f} on '{top_psi_feat}'; target bins={n_bins}, smoothing={eps})."
                ),
                metric_name="mean_psi",
                metric_value=mean_psi,
                details={
                    "mean_psi": mean_psi,
                    "max_psi": max_psi,
                    "top_psi_feature": top_psi_feat,
                    "n_bins": n_bins,
                    "eps": eps,
                },
            )
        )

        # Wasserstein diagnostic
        if mean_std_w is not None:
            findings.append(
                Finding(
                    dimension="drift",
                    severity=Severity.INFO,
                    title="Wasserstein-1 Distance Evaluated",
                    description=(
                        f"Mean 1D Wasserstein distance is {mean_w1:.4f} (max: {max_w1:.4f}); "
                        f"mean reference-standardized Wasserstein distance across {len(assessable_std_w_values)} "
                        f"feature(s) is {mean_std_w:.4f} (max: {max_std_w:.4f})."
                    ),
                    metric_name="mean_standardized_wasserstein",
                    metric_value=mean_std_w,
                    details={
                        "mean_wasserstein_1d": mean_w1,
                        "max_wasserstein_1d": max_w1,
                        "mean_standardized_wasserstein": mean_std_w,
                        "max_standardized_wasserstein": max_std_w,
                    },
                )
            )
        else:
            findings.append(
                Finding(
                    dimension="drift",
                    severity=Severity.INFO,
                    title="Standardized Wasserstein Distance Unavailable",
                    description=(
                        f"Mean raw 1D Wasserstein distance is {mean_w1:.4f}, but standardized Wasserstein "
                        f"distance is unavailable because all assessable features had zero reference variance "
                        f"with nonzero comparison shift."
                    ),
                    metric_name="mean_wasserstein_1d",
                    metric_value=mean_w1,
                    details={"undefined_standardized_wasserstein_features": undefined_std_w_features},
                )
            )

    if multivariate_energy_dist is not None:
        findings.append(
            Finding(
                dimension="drift",
                severity=Severity.INFO,
                title="Multivariate Energy Distance Diagnostic",
                description=(
                    f"Reference-scaled multivariate Energy Distance (square-root convention: "
                    f"sqrt(2*E||X-Y|| - E||X-X'|| - E||Y-Y'||)) across {n_complete_ref} complete reference "
                    f"and {n_complete_comp} complete comparison instance(s) is {multivariate_energy_dist:.4f}. "
                    f"Reported as a multivariate distributional diagnostic only."
                ),
                metric_name="multivariate_energy_distance",
                metric_value=multivariate_energy_dist,
                details={
                    "multivariate_energy_distance": multivariate_energy_dist,
                    "energy_distance_convention": "square_root",
                    "formula": "sqrt(max(0, 2 * E||X - Y|| - E||X - X'|| - E||Y - Y'||))",
                    "n_complete_ref": n_complete_ref,
                    "n_complete_comp": n_complete_comp,
                },
            )
        )
    elif is_assessed:
        findings.append(
            Finding(
                dimension="drift",
                severity=Severity.INFO,
                title="Multivariate Energy Distance Unavailable",
                description=(
                    f"Multivariate Energy Distance could not be evaluated because fewer than min_samples={min_samples} "
                    f"completely evaluated finite rows were present in both batches "
                    f"(reference: {n_complete_ref}, comparison: {n_complete_comp})."
                ),
                metric_name="multivariate_energy_distance",
                metric_value=None,
            )
        )

    if zero_variance_features:
        findings.append(
            Finding(
                dimension="drift",
                severity=Severity.INFO,
                title="Zero-Variance Reference Features Observed",
                description=(
                    f"{len(zero_variance_features)} feature(s) had zero reference variance ({zero_variance_features}). "
                    f"Matching constant comparison distributions yield 0.0 standardized Wasserstein; shifted comparison "
                    f"distributions yield undefined (None) standardized Wasserstein ({undefined_std_w_features})."
                ),
                metric_name="zero_variance_features_count",
                metric_value=float(len(zero_variance_features)),
                details={
                    "zero_variance_features": zero_variance_features,
                    "undefined_standardized_wasserstein_features": undefined_std_w_features,
                },
            )
        )

    if insufficient_data_features and is_assessed:
        findings.append(
            Finding(
                dimension="drift",
                severity=Severity.INFO,
                title="Features Excluded Due to Insufficient Observations",
                description=(
                    f"{len(insufficient_data_features)} feature(s) had fewer than min_samples={min_samples} finite "
                    f"evaluated observations and were excluded from drift aggregation: {insufficient_data_features}."
                ),
                metric_name="insufficient_data_features_count",
                metric_value=float(len(insufficient_data_features)),
                details={"insufficient_data_features": insufficient_data_features},
            )
        )

    if low_sample_bin_resolution_features or tied_quantile_bin_resolution_features:
        findings.append(
            Finding(
                dimension="drift",
                severity=Severity.INFO,
                title="Reduced PSI Bin Resolution Observed",
                description=(
                    f"Reduced effective PSI bin counts (< n_bins={n_bins}) were observed due to "
                    f"low reference sample counts ({low_sample_bin_resolution_features}) and/or tied "
                    f"quantile boundaries ({tied_quantile_bin_resolution_features}). Effective bin counts "
                    f"are reported per feature in feature_effective_bins."
                ),
                metric_name="low_bin_resolution_features_count",
                metric_value=float(len(low_bin_resolution_features)),
                details={
                    "n_bins_requested": n_bins,
                    "low_bin_resolution_features": low_bin_resolution_features,
                    "low_sample_bin_resolution_features": low_sample_bin_resolution_features,
                    "tied_quantile_bin_resolution_features": tied_quantile_bin_resolution_features,
                    "low_cardinality_features": low_cardinality_features,
                    "feature_effective_bins": feature_effective_bins,
                },
            )
        )

    if top_feature_changed is True or (importance_ranking_spearman is not None and importance_ranking_spearman < 1.0):
        findings.append(
            Finding(
                dimension="drift",
                severity=Severity.INFO,
                title="Global Feature Importance Ranking Comparison",
                description=(
                    f"Mean absolute attribution ranking correlation (Spearman) between reference and comparison "
                    f"is {importance_ranking_spearman if importance_ranking_spearman is not None else 'N/A'}; "
                    f"top importance feature: reference='{top_ref}', comparison='{top_comp}'. "
                    f"Importance ranking stability is distinct from distributional value drift."
                ),
                metric_name="importance_ranking_spearman",
                metric_value=importance_ranking_spearman,
                details={
                    "importance_ranking_spearman": importance_ranking_spearman,
                    "top_importance_feature_reference": top_ref,
                    "top_importance_feature_comparison": top_comp,
                    "top_importance_feature_changed": top_feature_changed,
                },
            )
        )

    canonical_meta: Dict[str, Any] = {
        "n_bins": n_bins,
        "eps": eps,
        "min_samples": min_samples,
        "zero_threshold": zero_threshold,
        "target_class": effective_target_class,
        "features_realigned": was_realigned,
        "composite_scoring": "deferred",
    }
    report_meta: Dict[str, Any] = dict(metadata) if metadata else {}
    report_meta.update(canonical_meta)

    return AuditReport(
        dimension="drift",
        metrics=metrics,
        findings=findings,
        is_assessed=is_assessed,
        score=None,  # Composite scoring deferred/unapproved without empirical calibration
        metadata=report_meta,
    )
