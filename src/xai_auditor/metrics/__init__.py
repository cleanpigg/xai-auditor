"""Mathematical and statistical explainability audit metrics."""

from xai_auditor.metrics.correlation import (
    pearson_correlation,
    spearman_rank_correlation,
)
from xai_auditor.metrics.drift import (
    calculate_feature_psi,
    calculate_wasserstein_distance_1d,
    population_stability_index,
    wasserstein_distance_1d,
)
from xai_auditor.metrics.fidelity import (
    calculate_attribution_effectiveness,
    compute_kar_curve,
    compute_roar_curve,
    evaluate_kar_curve,
    evaluate_roar_curve,
)
from xai_auditor.metrics.manipulation import (
    calculate_emi,
    calculate_explanation_manipulation_index,
    calculate_regime_manipulation_variance,
)
from xai_auditor.metrics.ranking import (
    kendall_tau_distance,
    rank_biased_overlap,
    top_k_jaccard,
    top_k_jaccard_similarity,
)
from xai_auditor.metrics.similarity import (
    attribution_variance,
    sign_agreement_ratio,
)

__all__ = [
    "pearson_correlation",
    "spearman_rank_correlation",
    "top_k_jaccard_similarity",
    "top_k_jaccard",
    "rank_biased_overlap",
    "kendall_tau_distance",
    "sign_agreement_ratio",
    "attribution_variance",
    "evaluate_roar_curve",
    "evaluate_kar_curve",
    "compute_roar_curve",
    "compute_kar_curve",
    "calculate_attribution_effectiveness",
    "calculate_feature_psi",
    "population_stability_index",
    "calculate_wasserstein_distance_1d",
    "wasserstein_distance_1d",
    "calculate_explanation_manipulation_index",
    "calculate_emi",
    "calculate_regime_manipulation_variance",
]

