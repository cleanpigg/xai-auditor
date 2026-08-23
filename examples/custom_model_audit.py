"""Example auditing a custom user-defined prediction callable or Scikit-Learn model."""

import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "src")))

from xai_auditor import Auditor


def custom_risk_scoring_rule(X_batch):
    """
    Arbitrary user-defined prediction function:
    Accepts 2D list of features, returns list of probabilities in [0.0, 1.0].
    """
    probs = []
    for row in X_batch:
        # Non-linear scoring rule: 0.6 * x0 - 0.4 * x1 + 0.8 * x2
        z = 0.6 * row[0] - 0.4 * row[1] + 0.8 * row[2]
        # Sigmoid
        p = 1.0 / (1.0 + (2.71828 ** (-z)))
        probs.append(p)
    return probs


def main() -> None:
    X = [
        [0.5, 1.0, 0.2],
        [0.1, 0.2, 0.9],
        [0.8, 0.4, 0.1],
        [0.3, 0.7, 0.6],
        [0.9, 1.2, 0.4],
        [0.2, 0.1, 0.8],
    ]
    feature_names = ["credit_score_norm", "revolving_balance", "inquiries_last_6m"]

    # Pass the function directly as the model
    auditor = Auditor(
        model=custom_risk_scoring_rule,
        X=X,
        feature_names=feature_names,
        dataset_name="Custom Scoring Function Benchmark",
        model_name="Custom Credit Risk Scoring Function",
    )
    result = auditor.run()

    print(f"Trust Score:      {result.trust_score} / 100")
    print(f"Risk Tier:        {result.risk_tier.value}")
    print(f"Approval Status:  {result.approval_status.value}")


if __name__ == "__main__":
    main()
