"""Similarity, sign agreement, and vector distance metrics."""

from typing import Sequence

from xai_auditor.core.linalg import cosine_similarity, euclidean_distance


def sign_agreement_ratio(u: Sequence[float], v: Sequence[float]) -> float:
    """
    Compute fraction of elements where sign(u_i) matches sign(v_i).
    Sign is defined as: +1 if x > 0, -1 if x < 0, 0 if abs(x) < 1e-9.
    """
    if len(u) != len(v) or not u:
        return 0.0

    def sgn(x: float) -> int:
        if abs(x) < 1e-9:
            return 0
        return 1 if x > 0 else -1

    matches = 0
    for a, b in zip(u, v):
        if sgn(a) == sgn(b):
            matches += 1

    return matches / len(u)


def attribution_variance(
    baseline_attributions: Sequence[Sequence[float]],
    perturbed_attributions: Sequence[Sequence[float]],
) -> float:
    """
    Compute mean squared attribution variance across instances and features:
    (1 / (N * p)) * sum_i sum_j (phi_{ij} - phi'_{ij})^2
    """
    n = len(baseline_attributions)
    if n == 0 or len(perturbed_attributions) != n:
        return 0.0

    p = len(baseline_attributions[0])
    if p == 0:
        return 0.0

    total_sq_err = 0.0
    for i in range(n):
        for j in range(p):
            diff = baseline_attributions[i][j] - perturbed_attributions[i][j]
            total_sq_err += diff * diff

    return total_sq_err / (n * p)
