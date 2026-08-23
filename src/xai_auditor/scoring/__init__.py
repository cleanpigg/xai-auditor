"""Scoring algorithms, trust score aggregation, and risk tiering."""

from xai_auditor.scoring.dimension_scores import (
    score_consistency,
    score_drift,
    score_fidelity,
    score_manipulation_resistance,
    score_operational_coverage,
    score_stability,
)
from xai_auditor.scoring.risk_classifier import classify_risk
from xai_auditor.scoring.trust_score import calculate_trust_score

__all__ = [
    "score_stability",
    "score_fidelity",
    "score_consistency",
    "score_manipulation_resistance",
    "score_drift",
    "score_operational_coverage",
    "calculate_trust_score",
    "classify_risk",
]
