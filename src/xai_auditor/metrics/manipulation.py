"""Adversarial and hyperparameter manipulation metrics (Explanation Manipulation Index)."""

import math
from typing import List, Sequence

from xai_auditor.core.linalg import mean, variance


def calculate_regime_manipulation_variance(
    regime_attributions: Sequence[Sequence[Sequence[float]]],
) -> float:
    """
    Compute mean attribution variance across multiple explainer parameter configurations.
    regime_attributions is a list of [instances x features] matrices across K configurations.
    """
    n_regimes = len(regime_attributions)
    if n_regimes < 2:
        return 0.0

    n_samples = len(regime_attributions[0])
    if n_samples == 0:
        return 0.0

    n_features = len(regime_attributions[0][0])
    if n_features == 0:
        return 0.0

    total_var = 0.0
    for i in range(n_samples):
        for j in range(n_features):
            values = [regime_attributions[r][i][j] for r in range(n_regimes)]
            total_var += variance(values, ddof=0)

    avg_var = total_var / (n_samples * n_features)
    return math.sqrt(avg_var)


def calculate_explanation_manipulation_index(
    lime_regime_attributions: Sequence[Sequence[Sequence[float]]],
    shap_regime_attributions: Sequence[Sequence[Sequence[float]]],
) -> float:
    """
    Calculate composite Explanation Manipulation Index (EMI):
    EMI = 0.7 * EMI_LIME + 0.3 * EMI_SHAP
    where EMI_explainer captures scaled cross-hyperparameter standard deviation.
    """
    var_lime = calculate_regime_manipulation_variance(lime_regime_attributions)
    var_shap = calculate_regime_manipulation_variance(shap_regime_attributions)

    # Scale to calibrated [0.0, 1.0] index
    emi_lime = min(1.0, var_lime * 8.0)
    emi_shap = min(1.0, var_shap * 4.0)

    emi_composite = 0.7 * emi_lime + 0.3 * emi_shap
    return max(0.0, min(1.0, emi_composite))


# Alias
calculate_emi = calculate_explanation_manipulation_index

