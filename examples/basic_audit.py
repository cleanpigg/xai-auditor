"""Basic end-to-end explainability audit example."""

import sys
import os

# Add src to path for direct execution
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "src")))

from xai_auditor import Auditor
from xai_auditor.models.builtins import BuiltinLogisticRegression


def main() -> None:
    # 1. Tabular feature matrix and ground-truth binary targets
    X = [
        [0.85, 1.2, 0.45, 0.90, 0.15],
        [0.20, 0.4, 0.10, 0.25, 0.80],
        [0.70, 1.0, 0.60, 0.75, 0.30],
        [0.15, 0.3, 0.05, 0.10, 0.90],
        [0.90, 1.5, 0.80, 0.95, 0.10],
        [0.30, 0.5, 0.20, 0.35, 0.70],
        [0.65, 0.9, 0.50, 0.60, 0.40],
        [0.10, 0.2, 0.05, 0.15, 0.95],
        [0.80, 1.1, 0.70, 0.85, 0.20],
        [0.40, 0.6, 0.30, 0.45, 0.60],
    ]
    y = [1, 0, 1, 0, 1, 0, 1, 0, 1, 0]
    feature_names = [
        "debt_to_income",
        "credit_lines",
        "delinquency_rate",
        "utilization_ratio",
        "liquid_reserves",
    ]

    # 2. Fit regularized model
    model = BuiltinLogisticRegression().fit(X, y)

    # 3. Instantiate and run explainability auditor
    auditor = Auditor(
        model=model,
        X=X,
        y=y,
        feature_names=feature_names,
        dataset_name="Consumer Credit Portfolio v4",
    )
    result = auditor.run()

    # 4. Print summary report
    print(result.summary())

    # 5. Access results programmatically
    print(f"\nTrust Score: {result.trust_score}")
    print(f"Risk Tier:   {result.risk_tier.value}")
    print(f"Is Approved: {result.is_approved}")


if __name__ == "__main__":
    main()
