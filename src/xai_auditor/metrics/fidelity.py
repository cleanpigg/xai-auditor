"""Attribution fidelity metrics including ROAR and KAR feature ablation curves."""

from typing import List, Sequence, Tuple

from xai_auditor.models.base import BaseModelAdapter


def evaluate_roar_curve(
    model: BaseModelAdapter,
    X: Sequence[Sequence[float]],
    attributions: Sequence[Sequence[float]],
    feature_means: Sequence[float],
    max_steps: int = 6,
) -> Tuple[List[float], float]:
    """
    ROAR (Remove and Retain / Retest):
    Greedily mask top-k features by replacing them with column marginal means mu_j.
    Measure the prediction probability delta |f(x) - f(x_ablated)|.
    """
    n_samples = len(X)
    if n_samples == 0:
        return [], 0.0

    n_features = len(X[0])
    steps = min(max_steps, n_features)

    base_preds = model.predict_proba(X)
    step_deltas: List[float] = []

    for step in range(1, steps + 1):
        ablated_X: List[List[float]] = []
        for i in range(n_samples):
            row = list(X[i])
            # Find top-k features by absolute attribution for this instance
            indexed_attr = sorted(
                enumerate(attributions[i]),
                key=lambda item: abs(item[1]),
                reverse=True,
            )
            top_features = [idx for idx, _ in indexed_attr[:step]]
            for f_idx in top_features:
                row[f_idx] = feature_means[f_idx]
            ablated_X.append(row)

        ablated_preds = model.predict_proba(ablated_X)
        avg_diff = sum(abs(base_preds[i] - ablated_preds[i]) for i in range(n_samples)) / n_samples
        step_deltas.append(avg_diff)

    overall_effectiveness = sum(step_deltas) / len(step_deltas) if step_deltas else 0.0
    return step_deltas, overall_effectiveness


def evaluate_kar_curve(
    model: BaseModelAdapter,
    X: Sequence[Sequence[float]],
    attributions: Sequence[Sequence[float]],
    feature_means: Sequence[float],
    max_steps: int = 6,
) -> Tuple[List[float], float]:
    """
    KAR (Keep and Retain):
    Initialize an all-mean baseline instance and greedily restore only the top-k features.
    Measure recovery of original prediction probability: 1.0 - |f(x) - f(x_restored)|.
    """
    n_samples = len(X)
    if n_samples == 0:
        return [], 0.0

    n_features = len(X[0])
    steps = min(max_steps, n_features)

    base_preds = model.predict_proba(X)
    step_recoveries: List[float] = []

    for step in range(1, steps + 1):
        restored_X: List[List[float]] = []
        for i in range(n_samples):
            row = list(feature_means)
            indexed_attr = sorted(
                enumerate(attributions[i]),
                key=lambda item: abs(item[1]),
                reverse=True,
            )
            top_features = [idx for idx, _ in indexed_attr[:step]]
            for f_idx in top_features:
                row[f_idx] = X[i][f_idx]
            restored_X.append(row)

        restored_preds = model.predict_proba(restored_X)
        avg_rec = sum(
            max(0.0, 1.0 - abs(base_preds[i] - restored_preds[i]))
            for i in range(n_samples)
        ) / n_samples
        step_recoveries.append(avg_rec)

    overall_recovery = sum(step_recoveries) / len(step_recoveries) if step_recoveries else 0.0
    return step_recoveries, overall_recovery


# Standard metric aliases
compute_roar_curve = evaluate_roar_curve
compute_kar_curve = evaluate_kar_curve


def calculate_attribution_effectiveness(
    roar_effectiveness: float,
    kar_recovery: float = 1.0,
) -> float:
    """Calculate combined attribution effectiveness score."""
    return max(0.0, min(1.0, 0.7 * roar_effectiveness + 0.3 * kar_recovery))

