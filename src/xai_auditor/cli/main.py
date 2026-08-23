"""Command-line interface for xai-auditor."""

import argparse
import csv
import json
import sys
from typing import Any, List, Optional, Tuple

from xai_auditor.auditor import Auditor
from xai_auditor.models.builtins import (
    BuiltinLogisticRegression,
    BuiltinMLP,
    BuiltinRandomForest,
    BuiltinXGBoost,
)


def load_csv_data(filepath: str, target_col: Optional[str] = None) -> Tuple[List[List[float]], Optional[List[int]], List[str]]:
    """Parse CSV file into feature matrix X, target y, and feature column names."""
    with open(filepath, "r", encoding="utf-8") as f:
        reader = csv.reader(f)
        headers = [h.strip() for h in next(reader)]

        target_idx = None
        if target_col is not None:
            if target_col in headers:
                target_idx = headers.index(target_col)
            else:
                raise ValueError(f"Target column '{target_col}' not found in headers: {headers}")
        else:
            # Check if last column is named 'target' or 'label'
            if headers[-1].lower() in ("target", "label", "y", "class", "is_default", "readmitted"):
                target_idx = len(headers) - 1

        feature_indices = [i for i in range(len(headers)) if i != target_idx]
        feature_names = [headers[i] for i in feature_indices]

        X_rows: List[List[float]] = []
        y_vals: Optional[List[int]] = [] if target_idx is not None else None

        for row in reader:
            if not row or all(c.strip() == "" for c in row):
                continue
            x_row: List[float] = []
            for idx in feature_indices:
                try:
                    x_row.append(float(row[idx].strip()))
                except ValueError:
                    x_row.append(float("nan"))
            X_rows.append(x_row)

            if target_idx is not None and y_vals is not None:
                try:
                    y_vals.append(int(float(row[target_idx].strip())))
                except ValueError:
                    y_vals.append(0)

    return X_rows, y_vals, feature_names


def main(args: Optional[List[str]] = None) -> int:
    """Main CLI entrypoint for `xai-audit`."""
    parser = argparse.ArgumentParser(
        prog="xai-audit",
        description="xai-auditor: Quantitative Explainability Auditing & Model Risk Management CLI",
    )
    parser.add_argument(
        "--data", "-d",
        type=str,
        required=True,
        help="Path to tabular dataset CSV file",
    )
    parser.add_argument(
        "--target", "-t",
        type=str,
        default=None,
        help="Name of target binary classification column in CSV",
    )
    parser.add_argument(
        "--model", "-m", "--model-family",
        type=str,
        default="logistic_regression",
        choices=["logistic_regression", "random_forest", "xgboost", "mlp"],
        help="Built-in model architecture to fit and audit (default: logistic_regression)",
    )
    parser.add_argument(
        "--output", "-o", "--output-json",
        type=str,
        default=None,
        help="Path to save machine-readable JSON audit certificate",
    )
    parser.add_argument(
        "--html", "--output-html",
        type=str,
        default=None,
        help="Path to save standalone HTML governance report",
    )

    parser.add_argument(
        "--quiet", "-q",
        action="store_true",
        help="Suppress plain-text terminal output",
    )

    parsed = parser.parse_args(args)

    try:
        X, y, feature_names = load_csv_data(parsed.data, target_col=parsed.target)
    except Exception as e:
        print(f"Error loading dataset: {e}", file=sys.stderr)
        return 1

    # Instantiate and fit chosen built-in model
    if parsed.model == "xgboost":
        model = BuiltinXGBoost()
    elif parsed.model == "random_forest":
        model = BuiltinRandomForest()
    elif parsed.model == "mlp":
        model = BuiltinMLP()
    else:
        model = BuiltinLogisticRegression()

    if y is not None:
        model.fit(X, y)

    auditor = Auditor(
        model=model,
        X=X,
        y=y,
        feature_names=feature_names,
        dataset_name=parsed.data,
    )

    result = auditor.run()

    if not parsed.quiet:
        print(result.summary())

    if parsed.output:
        result.save_json(parsed.output)
        print(f"JSON audit certificate saved to {parsed.output}")

    if parsed.html:
        result.save_html_report(parsed.html)
        print(f"HTML governance dossier saved to {parsed.html}")

    return 0 if result.is_approved else 2


if __name__ == "__main__":
    sys.exit(main())
