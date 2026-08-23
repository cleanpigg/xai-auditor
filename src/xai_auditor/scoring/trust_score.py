"""Composite Explainability Trust Score calculation."""

from typing import Dict, Optional

from xai_auditor.core.types import DIMENSION_WEIGHTS, AuditDimension


def calculate_trust_score(
    dimension_scores: Dict[AuditDimension, int],
    custom_weights: Optional[Dict[AuditDimension, float]] = None,
) -> int:
    """
    Calculate composite Explainability Trust Score (0 to 100).
    Trust Score = round(sum_d (w_d * Score_d) / sum_d w_d)
    Standard weights:
    Fidelity: 25%
    Stability: 20%
    Consistency: 15%
    Manipulation Resistance: 15%
    Explanation Drift: 15%
    Operational Coverage: 10%
    """
    weights = custom_weights if custom_weights is not None else DIMENSION_WEIGHTS

    total_weighted_score = 0.0
    total_weight = 0.0

    for dim, score in dimension_scores.items():
        w = weights.get(dim, 0.0)
        total_weighted_score += score * w
        total_weight += w

    if total_weight <= 0.0:
        return 0

    normalized_score = total_weighted_score / total_weight
    final_score = max(0, min(100, int(round(normalized_score))))
    return final_score
