"""Distributional drift metrics including Population Stability Index (PSI) and Wasserstein Distance."""

import math
from typing import List, Sequence, Tuple

from xai_auditor.core.linalg import mean, std_dev


def _compute_quantile(sorted_vals: Sequence[float], q: float) -> float:
    """Compute empirical quantile using linear interpolation on sorted sequence."""
    if not sorted_vals:
        return 0.0
    n = len(sorted_vals)
    if n == 1:
        return sorted_vals[0]
    pos = q * (n - 1)
    low_idx = int(math.floor(pos))
    high_idx = int(math.ceil(pos))
    weight = pos - low_idx
    return (1.0 - weight) * sorted_vals[low_idx] + weight * sorted_vals[high_idx]


def calculate_feature_psi(
    baseline_values: Sequence[float],
    monitoring_values: Sequence[float],
    n_bins: int = 4,
    bin_strategy: str = "quantile",
    eps: float = 1e-4,
) -> float:
    """
    Calculate Population Stability Index (PSI) for a continuous variable.
    Supports 'quantile' (default) and 'equal_width' binning strategies:
    PSI = sum_b (Actual_b - Expected_b) * ln(Actual_b / Expected_b)
    """
    if not baseline_values or not monitoring_values:
        return 0.0

    n_base = len(baseline_values)
    n_mon = len(monitoring_values)
    if n_base == 0 or n_mon == 0:
        return 0.0

    if bin_strategy == "equal_width":
        # Determine common bin edges from combined distribution
        combined = sorted(list(baseline_values) + list(monitoring_values))
        min_val = combined[0]
        max_val = combined[-1]

        if math.isclose(min_val, max_val, abs_tol=1e-9):
            return 0.0

        bin_edges = [min_val + i * (max_val - min_val) / n_bins for i in range(n_bins + 1)]
        bin_edges[-1] = max_val + 1e-9

        psi_total = 0.0
        for b in range(n_bins):
            low = bin_edges[b]
            high = bin_edges[b + 1]

            count_base = sum(1 for x in baseline_values if low <= x < high)
            count_mon = sum(1 for x in monitoring_values if low <= x < high)

            pct_base = max(eps, count_base / n_base)
            pct_mon = max(eps, count_mon / n_mon)

            psi_total += (pct_mon - pct_base) * math.log(pct_mon / pct_base)

        return max(0.0, psi_total)

    # Default 'quantile' binning based on baseline empirical distribution
    sorted_base = sorted(baseline_values)
    min_base, max_base = sorted_base[0], sorted_base[-1]
    min_mon, max_mon = min(monitoring_values), max(monitoring_values)

    # If both distributions are degenerate constant with same value
    if (
        math.isclose(min_base, max_base, abs_tol=1e-9)
        and math.isclose(min_mon, max_mon, abs_tol=1e-9)
        and math.isclose(min_base, min_mon, abs_tol=1e-9)
    ):
        return 0.0

    raw_edges = [_compute_quantile(sorted_base, i / n_bins) for i in range(n_bins + 1)]

    # Deduplicate edges for discrete or low-variance quantiles
    edges: List[float] = []
    for edge in raw_edges:
        if not edges or not math.isclose(edge, edges[-1], abs_tol=1e-9):
            edges.append(edge)

    # If duplicate quantiles reduced the number of bins below 2 intervals, but baseline has distinct values
    if len(edges) <= 2 and not math.isclose(min_base, max_base, abs_tol=1e-9):
        unique_vals: List[float] = []
        for v in sorted_base:
            if not unique_vals or not math.isclose(v, unique_vals[-1], abs_tol=1e-9):
                unique_vals.append(v)
        if len(unique_vals) > 2:
            step = max(1, (len(unique_vals) - 1) // n_bins)
            edges = [unique_vals[i] for i in range(0, len(unique_vals), step)]
            if not math.isclose(edges[-1], unique_vals[-1], abs_tol=1e-9):
                edges.append(unique_vals[-1])

    if len(edges) < 2:
        # All baseline values are constant but monitoring differs
        edges = [min_base, max_base if not math.isclose(min_base, max_base, abs_tol=1e-9) else min_base + 1e-6]

    # Ensure outer boundaries cover full monitoring support
    edges[0] = min(edges[0], min_mon, min_base) - 1e-9
    edges[-1] = max(edges[-1], max_mon, max_base) + 1e-9

    n_intervals = len(edges) - 1
    psi_total = 0.0

    for b in range(n_intervals):
        low = edges[b]
        high = edges[b + 1]

        if b == n_intervals - 1:
            count_base = sum(1 for x in baseline_values if low <= x <= high)
            count_mon = sum(1 for x in monitoring_values if low <= x <= high)
        else:
            count_base = sum(1 for x in baseline_values if low <= x < high)
            count_mon = sum(1 for x in monitoring_values if low <= x < high)

        pct_base = max(eps, count_base / n_base)
        pct_mon = max(eps, count_mon / n_mon)

        psi_total += (pct_mon - pct_base) * math.log(pct_mon / pct_base)

    return max(0.0, psi_total)


def calculate_wasserstein_distance_1d(
    u: Sequence[float],
    v: Sequence[float],
) -> float:
    """
    Compute 1D Wasserstein-1 (Earth Mover's) distance between two empirical distributions.
    W_1(u, v) = (1 / n) sum_i |u_{(i)} - v_{(i)}| when |u| == |v|
    or integrated difference of empirical CDFs.
    """
    if not u or not v:
        return 0.0

    sorted_u = sorted(u)
    sorted_v = sorted(v)

    # If equal length, standard closed-form quantile difference
    if len(sorted_u) == len(sorted_v):
        return sum(abs(a - b) for a, b in zip(sorted_u, sorted_v)) / len(sorted_u)

    # General CDF quantile matching
    n_pts = 100
    w_sum = 0.0
    for i in range(n_pts):
        q = (i + 0.5) / n_pts
        idx_u = min(len(sorted_u) - 1, int(q * len(sorted_u)))
        idx_v = min(len(sorted_v) - 1, int(q * len(sorted_v)))
        w_sum += abs(sorted_u[idx_u] - sorted_v[idx_v])

    return w_sum / n_pts


def calculate_standardized_wasserstein(
    baseline_values: Sequence[float],
    monitoring_values: Sequence[float],
    eps: float = 1e-6,
) -> float:
    """
    Compute standardized 1D Wasserstein-1 distance: W_1(base, mon) / sigma_baseline.
    Normalizes attribution shifts by baseline dispersion, handling zero-variance
    and small-sample edge cases gracefully.
    """
    if not baseline_values or not monitoring_values:
        return 0.0

    w1 = calculate_wasserstein_distance_1d(baseline_values, monitoring_values)

    if len(baseline_values) <= 1:
        sigma = 0.0
    else:
        sigma = std_dev(baseline_values, ddof=1)

    if sigma < eps:
        return 0.0 if w1 < eps else min(10.0, w1 / eps)

    return w1 / sigma


# Standard metric aliases
population_stability_index = calculate_feature_psi
wasserstein_distance_1d = calculate_wasserstein_distance_1d
standardized_wasserstein_distance_1d = calculate_standardized_wasserstein
calculate_standardized_wasserstein_distance = calculate_standardized_wasserstein


