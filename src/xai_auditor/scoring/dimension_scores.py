"""Dimension scoring functions and metric transformations."""

from typing import Any, Dict, Optional


def score_stability(local_consistency: float, rank_correlation: float) -> int:
    """
    Local Stability Dimension Score:
    Score = clip(round(local_consistency * 50 + rank_correlation * 45 + 5), 20, 99)
    """
    raw = local_consistency * 50.0 + max(0.0, rank_correlation) * 45.0 + 5.0
    return max(20, min(99, int(round(raw))))


def score_fidelity(roar_effectiveness: float) -> int:
    """
    Attribution Fidelity Dimension Score:
    Score = clip(round(55 + roar_effectiveness * 40), 45, 95)
    """
    raw = 55.0 + min(1.0, max(0.0, roar_effectiveness)) * 40.0
    return max(45, min(95, int(round(raw))))


def score_consistency(
    top_k_jaccard: float,
    sign_agreement: float,
    cosine_sim: float,
    rbo: float = 0.0,
) -> int:
    """
    Cross-Method Consistency Dimension Score:
    Incorporates Top-K Jaccard, Sign Agreement, Cosine Similarity, and Rank-Biased Overlap (RBO):
    Score = clip(round(J_k * 35 + Sign_agr * 30 + max(0, cos) * 20 + RBO * 15), 30, 95)
    """
    j_k = max(0.0, min(1.0, top_k_jaccard))
    sign_agr = max(0.0, min(1.0, sign_agreement))
    cos_val = max(0.0, min(1.0, cosine_sim))
    rbo_val = max(0.0, min(1.0, rbo))

    raw = j_k * 35.0 + sign_agr * 30.0 + cos_val * 20.0 + rbo_val * 15.0
    return max(30, min(95, int(round(raw))))


def score_manipulation_resistance(emi: float) -> int:
    """
    Manipulation Resistance Dimension Score:
    Score = clip(round(90 - EMI * 70), 30, 95)
    """
    emi_val = max(0.0, min(1.0, emi))
    raw = 90.0 - emi_val * 70.0
    return max(30, min(95, int(round(raw))))


def score_drift(
    mean_feature_psi: Optional[float] = None,
    mean_standardized_wasserstein: float = 0.0,
    max_feature_psi: Optional[float] = None,
) -> int:
    """
    Explanation Drift Dimension Score:
    Combines Mean Quantile PSI and Standardized Wasserstein Distance into a calibrated hybrid score in [35, 98].
    Also supports legacy max_feature_psi input for backward compatibility.
    """
    if mean_feature_psi is None and max_feature_psi is not None:
        # Legacy fallback
        psi_penalty = min(1.0, 3.0 * max(0.0, max_feature_psi))
        raw = (1.0 - psi_penalty) * 100.0
        return max(35, min(98, int(round(raw))))

    psi_val = mean_feature_psi if mean_feature_psi is not None else (max_feature_psi or 0.0)
    psi_comp = min(1.0, 2.0 * max(0.0, psi_val))
    wass_comp = min(1.0, 0.5 * max(0.0, mean_standardized_wasserstein))
    drift_signal = 0.6 * psi_comp + 0.4 * wass_comp
    penalty = min(1.0, drift_signal)
    raw = 98.0 - penalty * 63.0
    return max(35, min(98, int(round(raw))))


def score_operational_coverage(
    success_rate: float,
    p95_latency_ms: float,
) -> int:
    """
    Operational Coverage & Latency Dimension Score:
    Score = clip(round(success_rate * 0.95 + (1 if p95 < 50ms else 0) * 5), 0, 99)
    """
    sr = max(0.0, min(100.0, success_rate))
    latency_bonus = 5.0 if p95_latency_ms < 50.0 else 0.0
    raw = (sr * 0.95) + latency_bonus
    return max(0, min(99, int(round(raw))))
