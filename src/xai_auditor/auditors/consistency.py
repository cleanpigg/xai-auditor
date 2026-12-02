"""Consistency Auditor for evaluating cross-explainer ranking concordance."""

from collections.abc import Sequence
import itertools
import math
from typing import Any, Dict, List, Optional, Set, Tuple
import numpy as np

from scipy.stats import rankdata

from xai_auditor.core.batch import ExplanationBatch
from xai_auditor.core.exceptions import (
    ShapeMismatchError,
    ValidationError,
)
from xai_auditor.results.models import AuditReport, Finding, Severity


def _compute_rbo(
    ranked_list_a: Sequence[str],
    ranked_list_b: Sequence[str],
    p: float = 0.9,
    k: Optional[int] = None,
) -> float:
    """
    Compute Rank-Biased Overlap (RBO) between two ranked feature lists.

    Parameters
    ----------
    ranked_list_a : Sequence[str]
        First ordered sequence of feature names (descending importance).
    ranked_list_b : Sequence[str]
        Second ordered sequence of feature names (descending importance).
    p : float
        Persistence parameter in (0, 1). Default 0.9.
    k : Optional[int]
        Evaluation depth. Defaults to length of the lists.

    Returns
    -------
    float
        RBO score in [0.0, 1.0].
    """
    if not ranked_list_a or not ranked_list_b:
        return 0.0

    depth = min(len(ranked_list_a), len(ranked_list_b)) if k is None else min(len(ranked_list_a), len(ranked_list_b), k)
    if depth == 0:
        return 0.0

    seen_a: Set[str] = set()
    seen_b: Set[str] = set()
    rbo_sum = 0.0

    for d in range(1, depth + 1):
        item_a = ranked_list_a[d - 1]
        item_b = ranked_list_b[d - 1]

        seen_a.add(item_a)
        seen_b.add(item_b)

        overlap = len(seen_a & seen_b)
        agreement_d = overlap / d
        rbo_sum += (1.0 - p) * (p ** (d - 1)) * agreement_d

    overlap = len(seen_a & seen_b)
    rbo = rbo_sum + (overlap / depth) * (p ** depth)
    return float(max(0.0, min(1.0, rbo)))


def _compute_top_k_jaccard(
    ranked_list_a: Sequence[str],
    ranked_list_b: Sequence[str],
    k: int = 5,
) -> float:
    r"""
    Compute Jaccard similarity between the top-k feature sets of two rankings.

    Parameters
    ----------
    ranked_list_a : Sequence[str]
        First ordered feature list.
    ranked_list_b : Sequence[str]
        Second ordered feature list.
    k : int
        Top-k cutoff.

    Returns
    -------
    float
        Jaccard similarity |A \cap B| / |A \cup B| in [0.0, 1.0].
    """
    set_a = set(ranked_list_a[:k])
    set_b = set(ranked_list_b[:k])

    if not set_a and not set_b:
        return 0.0

    union_len = len(set_a | set_b)
    if union_len == 0:
        return 0.0

    return float(len(set_a & set_b) / union_len)


def _compute_spearman(
    ranks_a: np.ndarray,
    ranks_b: np.ndarray,
) -> Optional[float]:
    """
    Compute Spearman rank correlation between two aligned rank vectors.

    Parameters
    ----------
    ranks_a : np.ndarray
        Fractional rank vector for features under explainer A.
    ranks_b : np.ndarray
        Fractional rank vector for features under explainer B.

    Returns
    -------
    Optional[float]
        Spearman correlation in [-1.0, 1.0], or None if variance is zero or < 2 features.
    """
    n = len(ranks_a)
    if n < 2:
        return None

    var_a = float(np.var(ranks_a))
    var_b = float(np.var(ranks_b))

    if var_a <= 1e-15 or var_b <= 1e-15:
        # All items tied in one or both rankings: correlation is undefined
        return None

    # Pearson correlation on the fractional rank vectors
    cov = float(np.cov(ranks_a, ranks_b)[0, 1])
    std_a = math.sqrt(var_a * n / (n - 1))
    std_b = math.sqrt(var_b * n / (n - 1))

    if std_a <= 1e-15 or std_b <= 1e-15:
        return None

    corr = cov / (std_a * std_b)
    return float(max(-1.0, min(1.0, corr)))


def _compute_kendalls_w(
    rank_matrix: np.ndarray,
) -> Optional[float]:
    """
    Calculate Kendall's coefficient of concordance (W) across m judges (explainers) and n items (features).

    Parameters
    ----------
    rank_matrix : np.ndarray
        Matrix of shape (m, n) where each row contains the fractional ranks (1 to n)
        assigned by that explainer, with ties properly handled.

    Returns
    -------
    Optional[float]
        Kendall's W in [0.0, 1.0], or None if m < 3, n < 2, or maximum sum of squares is 0.
    """
    m, n = rank_matrix.shape
    if m < 3 or n < 2:
        return None

    # Sum of ranks for each object (column sum)
    r_j = np.sum(rank_matrix, axis=0)
    # Mean sum of ranks: m * (n + 1) / 2
    r_mean = m * (n + 1.0) / 2.0
    # Sum of squared deviations S
    s = float(np.sum((r_j - r_mean) ** 2))

    # Tie correction term for each judge i: T_i = sum (t^3 - t)
    total_tie_correction = 0.0
    for i in range(m):
        row = rank_matrix[i]
        _, counts = np.unique(row, return_counts=True)
        ties = counts[counts > 1]
        t_i = float(np.sum(ties ** 3 - ties))
        total_tie_correction += t_i

    denom = (m ** 2) * (n ** 3 - n) - m * total_tie_correction
    if denom <= 1e-15:
        return None

    w = 12.0 * s / denom
    return float(max(0.0, min(1.0, w)))


def _get_sorted_feature_names(
    feature_names: Sequence[str],
    magnitudes: np.ndarray,
) -> List[str]:
    """
    Sort feature names descending by magnitude, breaking ties deterministically by feature name.

    Parameters
    ----------
    feature_names : Sequence[str]
        Feature names.
    magnitudes : np.ndarray
        1D array of absolute attribution magnitudes.

    Returns
    -------
    List[str]
        Deterministic list of feature names ordered from highest to lowest importance.
    """
    # Key: (-magnitude, feature_name)
    paired = [(float(magnitudes[idx]), feature_names[idx]) for idx in range(len(feature_names))]
    paired.sort(key=lambda x: (-x[0], x[1]))
    return [name for _, name in paired]


def audit_consistency(
    batches: Sequence[ExplanationBatch],
    top_k: int = 5,
    rbo_p: float = 0.9,
    metadata: Optional[Dict[str, Any]] = None,
) -> AuditReport:
    """
    Audit cross-explainer ranking consistency and concordance across multiple explanation batches.

    Evaluates:
    - Rank-Biased Overlap (RBO): Feature ranking agreement weighted towards top features.
    - Top-K Jaccard: Set similarity between top-K feature subsets.
    - Spearman Rank Correlation: Monotonic rank correlation across common features.
    - Kendall's W: Coefficient of concordance across 3 or more explainers.
    - Top-1 Dominance Agreement: Proportion of instances where all explainers identify identical top driver.

    Parameters
    ----------
    batches : Sequence[ExplanationBatch]
        Two or more ExplanationBatch objects evaluating the same instances.
    top_k : int
        Top-k cutoff for set overlap (default: 5).
    rbo_p : float
        Persistence parameter for RBO in (0, 1) (default: 0.9).
    metadata : Optional[Dict[str, Any]]
        Optional additional run metadata.

    Returns
    -------
    AuditReport
        Structured audit report containing pairwise and aggregate consistency metrics and findings.

    Raises
    ------
    ValidationError
        If input is not a valid sequence of at least 2 ExplanationBatch objects,
        if top_k or rbo_p are invalid, or if target classes conflict.
    """
    if (
        not isinstance(batches, Sequence)
        or isinstance(batches, (str, bytes, bytearray))
        or len(batches) < 2
    ):
        got_desc = (
            str(len(batches))
            if (isinstance(batches, Sequence) and not isinstance(batches, (str, bytes, bytearray)))
            else type(batches).__name__
        )
        raise ValidationError(
            f"audit_consistency requires at least 2 ExplanationBatch objects to compare, got {got_desc}."
        )

    batches = list(batches)

    for idx, b in enumerate(batches):
        if not isinstance(b, ExplanationBatch):
            raise ValidationError(
                f"Element at index {idx} in batches is not an ExplanationBatch, got '{type(b).__name__}'."
            )

    if isinstance(top_k, (bool, np.bool_)) or not isinstance(top_k, (int, np.integer)) or int(top_k) < 1:
        raise ValidationError(f"top_k must be a positive integer >= 1, got {top_k!r}.")
    top_k = int(top_k)

    if isinstance(rbo_p, (bool, np.bool_)) or not isinstance(rbo_p, (int, float, np.integer, np.floating)):
        raise ValidationError(
            f"rbo_p must be a finite number strictly between 0 and 1, got {rbo_p!r}."
        )
    rbo_p = float(rbo_p)
    if not math.isfinite(rbo_p) or rbo_p <= 0.0 or rbo_p >= 1.0:
        raise ValidationError(
            f"rbo_p must be a finite number strictly between 0 and 1, got {rbo_p}."
        )

    # 1. Validation across batches
    n_instances = batches[0].n_instances
    resolved_target_class: Optional[int] = (
        int(batches[0].target_class) if batches[0].target_class is not None else None
    )
    resolved_target_source_idx: Optional[int] = 0 if resolved_target_class is not None else None

    for idx, b in enumerate(batches[1:], start=1):
        if b.n_instances != n_instances:
            raise ShapeMismatchError(
                f"Instance count mismatch between batches[0] ({n_instances} instances) and batches[{idx}] ({b.n_instances} instances). "
                f"Batches must evaluate the identical set of instances."
            )
        if b.target_class is not None:
            batch_tc = int(b.target_class)
            if resolved_target_class is None:
                resolved_target_class = batch_tc
                resolved_target_source_idx = idx
            elif batch_tc != resolved_target_class:
                raise ValidationError(
                    f"Target class mismatch between batches[{resolved_target_source_idx}] "
                    f"(target_class={resolved_target_class}) and batches[{idx}] (target_class={batch_tc}). "
                    f"Cross-method comparisons must refer to the same target class."
                )

    m_explainers = len(batches)
    explainer_names = [f"{b.explainer_name}_{idx}" if [x.explainer_name for x in batches].count(b.explainer_name) > 1 else b.explainer_name for idx, b in enumerate(batches)]

    # 2. Per-instance and pairwise metric accumulation
    # Pairwise index pairs: (0, 1), (0, 2), ..., (1, 2)
    pairs = list(itertools.combinations(range(m_explainers), 2))

    pairwise_rbo_accum: Dict[Tuple[int, int], List[float]] = {p: [] for p in pairs}
    pairwise_jaccard_accum: Dict[Tuple[int, int], List[float]] = {p: [] for p in pairs}
    pairwise_spearman_accum: Dict[Tuple[int, int], List[float]] = {p: [] for p in pairs}
    pairwise_common_features_count: Dict[Tuple[int, int], List[int]] = {p: [] for p in pairs}

    per_instance_results: List[Dict[str, Any]] = []
    top_1_dominance_matches = 0
    assessable_top_1_instances = 0
    unavailable_comparisons_count = 0

    instance_kendall_w_list: List[Optional[float]] = []

    for i in range(n_instances):
        inst_summary: Dict[str, Any] = {
            "instance_index": i,
            "pairwise": {},
            "top_1_agreement": None,
            "kendalls_w": None,
        }

        # For each explainer, get finite evaluated features and their absolute magnitudes
        explainer_valid_features: List[Dict[str, float]] = []
        explainer_top_1_feature: List[Optional[str]] = []

        for b_idx, b in enumerate(batches):
            mask = b.evaluated_mask[i] if b.evaluated_mask is not None else np.ones(b.n_features, dtype=bool)
            raw_vals = b.values[i]
            names = b.feature_names

            # Extract finite evaluated entries
            feat_mag_map: Dict[str, float] = {}
            for f_idx in range(b.n_features):
                if mask[f_idx]:
                    val = raw_vals[f_idx]
                    if np.isfinite(val):
                        feat_mag_map[names[f_idx]] = float(abs(val))

            explainer_valid_features.append(feat_mag_map)

            # Determine top-1 feature for this explainer on instance i
            if feat_mag_map:
                sorted_f = sorted(feat_mag_map.keys(), key=lambda f: (-feat_mag_map[f], f))
                explainer_top_1_feature.append(sorted_f[0])
            else:
                explainer_top_1_feature.append(None)

        # Pairwise calculations for instance i
        pair_metrics_for_inst: Dict[str, Any] = {}
        for (idx_a, idx_b) in pairs:
            pair_key = f"{explainer_names[idx_a]}_vs_{explainer_names[idx_b]}"
            map_a = explainer_valid_features[idx_a]
            map_b = explainer_valid_features[idx_b]

            # Common features evaluated and finite in BOTH batches
            common_features = sorted(list(set(map_a.keys()) & set(map_b.keys())))
            n_common = len(common_features)
            pairwise_common_features_count[(idx_a, idx_b)].append(n_common)

            if n_common < 1:
                unavailable_comparisons_count += 1
                pair_metrics_for_inst[pair_key] = {
                    "common_features": 0,
                    "rbo": None,
                    "top_k_jaccard": None,
                    "spearman": None,
                }
                continue

            # Ranked list of common features
            # Sort descending by magnitude, breaking ties by feature name
            ranked_a = sorted(common_features, key=lambda f: (-map_a[f], f))
            ranked_b = sorted(common_features, key=lambda f: (-map_b[f], f))

            rbo_val = _compute_rbo(ranked_a, ranked_b, p=rbo_p)
            jaccard_val = _compute_top_k_jaccard(ranked_a, ranked_b, k=top_k)

            pairwise_rbo_accum[(idx_a, idx_b)].append(rbo_val)
            pairwise_jaccard_accum[(idx_a, idx_b)].append(jaccard_val)

            # Spearman correlation over common features
            # Use scipy.stats.rankdata (higher magnitude = rank 1 or standard rank)
            if n_common >= 2:
                # Negate so highest magnitude gets rank 1
                mags_a = np.array([map_a[f] for f in common_features])
                mags_b = np.array([map_b[f] for f in common_features])
                ranks_a = rankdata(-mags_a, method="average")
                ranks_b = rankdata(-mags_b, method="average")
                spearman_val = _compute_spearman(ranks_a, ranks_b)
                if spearman_val is not None:
                    pairwise_spearman_accum[(idx_a, idx_b)].append(spearman_val)
            else:
                spearman_val = None

            pair_metrics_for_inst[pair_key] = {
                "common_features": n_common,
                "rbo": rbo_val,
                "top_k_jaccard": jaccard_val,
                "spearman": spearman_val,
            }

        inst_summary["pairwise"] = pair_metrics_for_inst

        # Top-1 Dominance Agreement across all explainers for instance i
        valid_top1s = [t for t in explainer_top_1_feature if t is not None]
        if len(valid_top1s) == m_explainers:
            assessable_top_1_instances += 1
            all_agree = (len(set(valid_top1s)) == 1)
            if all_agree:
                top_1_dominance_matches += 1
            inst_summary["top_1_agreement"] = all_agree
        else:
            inst_summary["top_1_agreement"] = None

        # Kendall's W for instance i (if m_explainers >= 3)
        if m_explainers >= 3:
            # Common features across ALL explainers for instance i
            all_common = set(explainer_valid_features[0].keys())
            for idx in range(1, m_explainers):
                all_common &= set(explainer_valid_features[idx].keys())
            sorted_all_common = sorted(list(all_common))

            if len(sorted_all_common) >= 2:
                # Build (m, n) rank matrix
                m_ranks = []
                for b_idx in range(m_explainers):
                    mags = np.array([explainer_valid_features[b_idx][f] for f in sorted_all_common])
                    # rankdata: higher magnitude gets lower rank number (1 = top)
                    r = rankdata(-mags, method="average")
                    m_ranks.append(r)
                rank_matrix = np.array(m_ranks)
                w_val = _compute_kendalls_w(rank_matrix)
                inst_summary["kendalls_w"] = w_val
                if w_val is not None:
                    instance_kendall_w_list.append(w_val)
            else:
                inst_summary["kendalls_w"] = None

        per_instance_results.append(inst_summary)

    # 3. Aggregate Pairwise Metrics
    pairwise_results: Dict[str, Any] = {}
    all_rbo_values: List[float] = []
    all_jaccard_values: List[float] = []
    all_spearman_values: List[float] = []

    for (idx_a, idx_b) in pairs:
        pair_key = f"{explainer_names[idx_a]}_vs_{explainer_names[idx_b]}"
        rbo_list = pairwise_rbo_accum[(idx_a, idx_b)]
        jaccard_list = pairwise_jaccard_accum[(idx_a, idx_b)]
        spearman_list = pairwise_spearman_accum[(idx_a, idx_b)]
        common_counts = pairwise_common_features_count[(idx_a, idx_b)]

        mean_rbo = float(np.mean(rbo_list)) if rbo_list else None
        mean_jaccard = float(np.mean(jaccard_list)) if jaccard_list else None
        mean_spearman = float(np.mean(spearman_list)) if spearman_list else None
        mean_common = float(np.mean(common_counts)) if common_counts else 0.0

        if rbo_list:
            all_rbo_values.extend(rbo_list)
        if jaccard_list:
            all_jaccard_values.extend(jaccard_list)
        if spearman_list:
            all_spearman_values.extend(spearman_list)

        pairwise_results[pair_key] = {
            "mean_rbo": mean_rbo,
            "mean_top_k_jaccard": mean_jaccard,
            "mean_spearman": mean_spearman,
            "mean_common_features": mean_common,
            "assessed_comparisons": len(rbo_list),
        }

    # 4. Global Aggregates
    aggregate_rbo = float(np.mean(all_rbo_values)) if all_rbo_values else None
    aggregate_jaccard = float(np.mean(all_jaccard_values)) if all_jaccard_values else None
    aggregate_spearman = float(np.mean(all_spearman_values)) if all_spearman_values else None
    aggregate_kendall_w = float(np.mean(instance_kendall_w_list)) if instance_kendall_w_list else None

    top_1_dominance = (
        float(top_1_dominance_matches / assessable_top_1_instances)
        if assessable_top_1_instances > 0
        else None
    )

    metrics: Dict[str, Any] = {
        "mean_rbo": aggregate_rbo,
        "mean_top_k_jaccard": aggregate_jaccard,
        "mean_spearman": aggregate_spearman,
        "kendalls_w": aggregate_kendall_w,
        "top_1_dominance_agreement": top_1_dominance,
        "n_instances": n_instances,
        "n_explainers": m_explainers,
        "explainer_names": explainer_names,
        "top_k": top_k,
        "rbo_p": rbo_p,
        "assessable_top_1_instances": assessable_top_1_instances,
        "top_1_dominance_matches": top_1_dominance_matches,
        "total_pairwise_comparisons": len(pairs) * n_instances,
        "assessed_pairwise_comparisons": len(all_rbo_values),
        "unavailable_comparisons_count": unavailable_comparisons_count,
        "pairwise_results": pairwise_results,
        "per_instance_results": per_instance_results,
    }

    # 5. Diagnostic Findings
    findings: List[Finding] = []

    # Finding: Top-1 Dominance Agreement
    if top_1_dominance is not None:
        findings.append(
            Finding(
                dimension="consistency",
                severity=Severity.INFO,
                title="Top-1 Dominance Agreement Evaluated",
                description=(
                    f"Top-1 Dominance Agreement across all {m_explainers} explainers is {top_1_dominance:.2%} "
                    f"({top_1_dominance_matches} of {assessable_top_1_instances} assessable instances agreed on the primary feature)."
                ),
                metric_name="top_1_dominance_agreement",
                metric_value=top_1_dominance,
                details={
                    "top_1_dominance_agreement": top_1_dominance,
                    "matches": top_1_dominance_matches,
                    "assessable": assessable_top_1_instances,
                },
            )
        )

    # Finding: Rank-Biased Overlap
    if aggregate_rbo is not None:
        findings.append(
            Finding(
                dimension="consistency",
                severity=Severity.INFO,
                title="Aggregate Rank-Biased Overlap (RBO)",
                description=(
                    f"Aggregate RBO across pairwise explainer comparisons is {aggregate_rbo:.3f} (p={rbo_p}). "
                    f"RBO evaluates top-weighted rank concordance across common evaluated features."
                ),
                metric_name="mean_rbo",
                metric_value=aggregate_rbo,
                details={"rbo_p": rbo_p, "mean_rbo": aggregate_rbo},
            )
        )

    # Finding: Top-K Jaccard
    if aggregate_jaccard is not None:
        findings.append(
            Finding(
                dimension="consistency",
                severity=Severity.INFO,
                title="Top-K Feature Set Overlap (Jaccard)",
                description=(
                    f"Aggregate Top-{top_k} Jaccard set similarity across pairwise comparisons is {aggregate_jaccard:.3f}."
                ),
                metric_name="mean_top_k_jaccard",
                metric_value=aggregate_jaccard,
                details={"top_k": top_k, "mean_top_k_jaccard": aggregate_jaccard},
            )
        )

    # Finding: Spearman Rank Correlation
    if aggregate_spearman is not None:
        findings.append(
            Finding(
                dimension="consistency",
                severity=Severity.INFO,
                title="Spearman Rank Correlation",
                description=(
                    f"Mean Spearman rank correlation across pairwise comparisons is {aggregate_spearman:.3f}."
                ),
                metric_name="mean_spearman",
                metric_value=aggregate_spearman,
                details={"mean_spearman": aggregate_spearman},
            )
        )

    # Finding: Kendall's W
    if m_explainers >= 3:
        if aggregate_kendall_w is not None:
            findings.append(
                Finding(
                    dimension="consistency",
                    severity=Severity.INFO,
                    title="Kendall's Coefficient of Concordance (W)",
                    description=(
                        f"Kendall's W across {m_explainers} explainers is {aggregate_kendall_w:.3f}. "
                        f"Kendall's W measures overall concordance among 3 or more judges (0 = complete disagreement, 1 = unanimous agreement)."
                    ),
                    metric_name="kendalls_w",
                    metric_value=aggregate_kendall_w,
                    details={"m_explainers": m_explainers, "kendalls_w": aggregate_kendall_w},
                )
            )
        else:
            findings.append(
                Finding(
                    dimension="consistency",
                    severity=Severity.INFO,
                    title="Kendall's W Unavailable",
                    description=(
                        f"Kendall's W could not be evaluated across {m_explainers} explainers because insufficient "
                        f"common evaluated features (>= 2) were present across all explainers."
                    ),
                    metric_name="kendalls_w",
                    metric_value=None,
                )
            )

    # Finding: Unavailable comparisons warning if any
    if unavailable_comparisons_count > 0:
        findings.append(
            Finding(
                dimension="consistency",
                severity=Severity.INFO,
                title="Unavailable Pairwise Comparisons Observed",
                description=(
                    f"{unavailable_comparisons_count} pairwise comparison instances had 0 common evaluated features "
                    f"and were reported as unavailable."
                ),
                metric_name="unavailable_comparisons_count",
                metric_value=float(unavailable_comparisons_count),
                details={"unavailable_comparisons_count": unavailable_comparisons_count},
            )
        )

    canonical_meta: Dict[str, Any] = {
        "n_batches": m_explainers,
        "explainer_names": explainer_names,
        "target_class": resolved_target_class,
    }
    report_meta: Dict[str, Any] = dict(metadata) if metadata else {}
    report_meta.update(canonical_meta)

    is_assessed = (
        len(all_rbo_values) > 0
        or assessable_top_1_instances > 0
        or aggregate_kendall_w is not None
    )

    return AuditReport(
        dimension="consistency",
        metrics=metrics,
        findings=findings,
        is_assessed=is_assessed,
        score=None,  # Scoring is deferred/unapproved
        metadata=report_meta,
    )
