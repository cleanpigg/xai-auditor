"""Dataset, target, and input validation engine for xai-auditor."""

import math
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple, Union

from xai_auditor.core.exceptions import (
    CardinalityError,
    DatasetError,
    InsufficientDataError,
    TargetError,
    ValidationError,
    ZeroVarianceError,
)
from xai_auditor.core.linalg import std_dev


class DatasetValidator:
    """Validates tabular datasets, target variables, and feature matrices."""

    MIN_SAMPLES: int = 5
    MIN_FEATURES: int = 1

    @classmethod
    def validate_dataset(
        cls,
        X: Any,
        y: Optional[Any] = None,
        feature_names: Optional[Sequence[str]] = None,
        min_samples: Optional[int] = None,
    ) -> Tuple[List[List[float]], Optional[List[int]], List[str]]:
        """
        Validate and standardize tabular inputs into pure Python float matrix.
        Supports lists, nested sequences, pandas DataFrames, numpy arrays, etc.
        """
        req_min_samples = min_samples if min_samples is not None else cls.MIN_SAMPLES

        # 1. Convert and validate X
        X_matrix, inferred_feature_names = cls._convert_features(X, feature_names)

        n_samples = len(X_matrix)
        if n_samples < req_min_samples:
            raise InsufficientDataError(
                f"Dataset contains {n_samples} samples, but a minimum of {req_min_samples} "
                "is required for statistical explainability auditing."
            )

        n_features = len(X_matrix[0]) if n_samples > 0 else 0
        if n_features < cls.MIN_FEATURES:
            raise DatasetError(f"Dataset contains {n_features} features. Minimum required is {cls.MIN_FEATURES}.")

        # 2. Check for NaN/Inf values and impute or validate
        cleaned_X = cls._clean_and_impute_matrix(X_matrix)

        # 3. Check for zero variance across entire dataset
        zero_var_indices = []
        for j in range(n_features):
            col_vals = [cleaned_X[i][j] for i in range(n_samples)]
            col_std = std_dev(col_vals)
            if col_std < 1e-12:
                zero_var_indices.append(j)

        if len(zero_var_indices) == n_features:
            raise ZeroVarianceError(
                "All features in dataset have zero variance (constant values). "
                "Explainability auditing cannot proceed on constant feature matrices."
            )

        # 4. Validate y if provided
        cleaned_y: Optional[List[int]] = None
        if y is not None:
            cleaned_y = cls._validate_target(y, n_samples)

        return cleaned_X, cleaned_y, inferred_feature_names

    @classmethod
    def _convert_features(
        cls, X: Any, feature_names: Optional[Sequence[str]]
    ) -> Tuple[List[List[float]], List[str]]:
        """Convert various input types (Pandas, NumPy, List) to 2D float list."""
        if X is None:
            raise DatasetError("Feature matrix X cannot be None.")

        # Pandas DataFrame check
        if hasattr(X, "columns") and hasattr(X, "values"):
            inferred_names = [str(col) for col in X.columns]
            raw_data = X.values.tolist() if hasattr(X.values, "tolist") else list(X.values)
            final_names = list(feature_names) if feature_names is not None else inferred_names
            matrix = [[cls._parse_float(val) for val in row] for row in raw_data]
            return matrix, final_names

        # NumPy ndarray check
        if hasattr(X, "tolist") and hasattr(X, "shape"):
            raw_data = X.tolist()
            if not isinstance(raw_data, list) or (raw_data and not isinstance(raw_data[0], list)):
                raise DatasetError("Feature array must be a 2-dimensional matrix.")
            n_cols = len(raw_data[0]) if raw_data else 0
            final_names = (
                list(feature_names)
                if feature_names is not None
                else [f"feature_{j}" for j in range(n_cols)]
            )
            matrix = [[cls._parse_float(val) for val in row] for row in raw_data]
            return matrix, final_names

        # Python nested sequence
        if isinstance(X, (list, tuple)):
            if not X:
                raise InsufficientDataError("Feature matrix X is empty.")
            if not isinstance(X[0], (list, tuple)):
                raise DatasetError("Feature matrix X must be a 2D sequence of rows.")

            n_cols = len(X[0])
            for i, row in enumerate(X):
                if len(row) != n_cols:
                    raise DatasetError(
                        f"Inconsistent column count at row {i}: expected {n_cols}, got {len(row)}."
                    )

            final_names = (
                list(feature_names)
                if feature_names is not None
                else [f"feature_{j}" for j in range(n_cols)]
            )
            matrix = [[cls._parse_float(val) for val in row] for row in X]
            return matrix, final_names

        raise DatasetError(f"Unsupported dataset type: {type(X)}. Expected DataFrame, ndarray, or list of lists.")

    @classmethod
    def _parse_float(cls, val: Any) -> float:
        """Parse value to float, converting None/nan/invalid to float('nan')."""
        if val is None:
            return float("nan")
        if isinstance(val, (int, float)):
            if math.isinf(val):
                return 1e6 if val > 0 else -1e6
            return float(val)
        try:
            parsed = float(val)
            if math.isinf(parsed):
                return 1e6 if parsed > 0 else -1e6
            return parsed
        except (ValueError, TypeError):
            # Categorical string or unparseable: return NaN for imputation
            return float("nan")

    @classmethod
    def _clean_and_impute_matrix(cls, matrix: List[List[float]]) -> List[List[float]]:
        """Impute NaN/Missing values in numeric matrix with column mean."""
        n_samples = len(matrix)
        n_features = len(matrix[0])

        col_means = []
        for j in range(n_features):
            valid_vals = [matrix[i][j] for i in range(n_samples) if not math.isnan(matrix[i][j])]
            col_mean = sum(valid_vals) / len(valid_vals) if valid_vals else 0.0
            col_means.append(col_mean)

        cleaned: List[List[float]] = []
        for i in range(n_samples):
            row: List[float] = []
            for j in range(n_features):
                val = matrix[i][j]
                if math.isnan(val):
                    row.append(col_means[j])
                else:
                    row.append(val)
            cleaned.append(row)
        return cleaned

    @classmethod
    def _validate_target(cls, y: Any, expected_samples: int) -> List[int]:
        """Validate binary classification target array."""
        # Convert Pandas Series / NumPy
        if hasattr(y, "tolist"):
            y_list = y.tolist()
        elif isinstance(y, (list, tuple)):
            y_list = list(y)
        else:
            raise TargetError(f"Unsupported target type: {type(y)}. Expected list, Series, or 1D array.")

        if len(y_list) != expected_samples:
            raise TargetError(
                f"Target length mismatch: X has {expected_samples} samples, but y has {len(y_list)} samples."
            )

        # Check unique distinct classes
        unique_classes = set(y_list)
        if len(unique_classes) == 0:
            raise TargetError("Target array y cannot be empty.")

        if len(unique_classes) == 1:
            raise CardinalityError(
                f"Target array contains only a single unique class: {unique_classes}. "
                "Binary classification requires two classes."
            )

        if len(unique_classes) > 2:
            raise CardinalityError(
                f"Target array contains {len(unique_classes)} distinct classes: {unique_classes}. "
                "xai-auditor currently supports binary classification only."
            )

        # Map classes to {0, 1}
        sorted_classes = sorted(list(unique_classes))
        class_map = {sorted_classes[0]: 0, sorted_classes[1]: 1}
        mapped_y = [class_map[val] for val in y_list]
        return mapped_y

    validate = validate_dataset
    validate_tabular = validate_dataset
