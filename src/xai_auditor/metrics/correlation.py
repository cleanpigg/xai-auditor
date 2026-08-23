"""Correlation and rank correlation metrics."""

import math
from typing import Sequence

from xai_auditor.core.linalg import mean, rank_data, std_dev


def pearson_correlation(u: Sequence[float], v: Sequence[float]) -> float:
    """
    Compute Pearson product-moment correlation coefficient:
    r = sum((u_i - u_bar)(v_i - v_bar)) / (sqrt(sum(u_i - u_bar)^2) * sqrt(sum(v_i - v_bar)^2))
    """
    if len(u) != len(v) or len(u) < 2:
        return 0.0

    mean_u = mean(u)
    mean_v = mean(v)

    cov = sum((u[i] - mean_u) * (v[i] - mean_v) for i in range(len(u)))
    var_u = sum((x - mean_u) ** 2 for x in u)
    var_v = sum((y - mean_v) ** 2 for y in v)

    denom = math.sqrt(var_u * var_v)
    if denom < 1e-12:
        return 0.0

    return max(-1.0, min(1.0, cov / denom))


def spearman_rank_correlation(u: Sequence[float], v: Sequence[float]) -> float:
    """
    Compute Spearman rank-order correlation coefficient:
    rho = 1 - (6 * sum(d_i^2)) / (n * (n^2 - 1))
    or Pearson correlation on fractional rank vectors.
    """
    if len(u) != len(v) or len(u) < 2:
        return 0.0

    rank_u = rank_data(u)
    rank_v = rank_data(v)

    return pearson_correlation(rank_u, rank_v)
