"""Core input validation utilities for xai-auditor."""

from typing import Any, Optional, Sequence, Tuple
import numpy as np

from xai_auditor.core.exceptions import (
    NumericalIntegrityError,
    ShapeMismatchError,
    ValidationError,
)


def validate_2d_array(
    arr: Any,
    name: str = "array",
    allow_nan: bool = True,
    allow_inf: bool = True,
) -> np.ndarray:
    """
    Validate that input can be represented as a 2D float64 NumPy array.

    Parameters
    ----------
    arr : Any
        Input array-like object.
    name : str
        Descriptive parameter name for error messages.
    allow_nan : bool
        If False, raises NumericalIntegrityError if any NaN is detected.
    allow_inf : bool
        If False, raises NumericalIntegrityError if any Inf is detected.

    Returns
    -------
    np.ndarray
        Validated 2D float64 numpy array.
    """
    if arr is None:
        raise ValidationError(f"{name} cannot be None.")

    try:
        np_arr = np.asarray(arr, dtype=np.float64)
    except (ValueError, TypeError) as exc:
        raise ValidationError(f"{name} could not be converted to a float64 array: {exc}") from exc

    if np_arr.ndim != 2:
        raise ShapeMismatchError(
            f"{name} must be a 2-dimensional array of shape (n_instances, n_features), got {np_arr.ndim}D with shape {np_arr.shape}."
        )

    if np_arr.shape[0] == 0:
        raise ValidationError(f"{name} must contain at least 1 instance (row), got 0.")

    if np_arr.shape[1] == 0:
        raise ValidationError(f"{name} must contain at least 1 feature (column), got 0.")

    if not allow_nan and np.isnan(np_arr).any():
        nan_count = int(np.isnan(np_arr).sum())
        raise NumericalIntegrityError(f"{name} contains {nan_count} NaN value(s).")

    if not allow_inf and np.isinf(np_arr).any():
        inf_count = int(np.isinf(np_arr).sum())
        raise NumericalIntegrityError(f"{name} contains {inf_count} infinite value(s).")

    return np_arr


def validate_feature_names(
    feature_names: Optional[Sequence[str]],
    n_features: int,
) -> Tuple[str, ...]:
    """
    Validate and return canonical tuple of feature names.

    Parameters
    ----------
    feature_names : Optional[Sequence[str]]
        Explicit feature names or None.
    n_features : int
        Expected feature count matching array shape.

    Returns
    -------
    Tuple[str, ...]
        Tuple of validated feature names.
    """
    if feature_names is None:
        return tuple(f"feature_{i}" for i in range(n_features))

    names_list = list(feature_names)
    if len(names_list) != n_features:
        raise ShapeMismatchError(
            f"Feature names count ({len(names_list)}) does not match attribution feature dimension ({n_features})."
        )

    # Coerce to strings and strip whitespace
    cleaned_names = tuple(str(name).strip() for name in names_list)

    if any(len(n) == 0 for n in cleaned_names):
        raise ValidationError("Feature names cannot contain empty strings.")

    seen = set()
    duplicates = []
    for name in cleaned_names:
        if name in seen and name not in duplicates:
            duplicates.append(name)
        seen.add(name)

    if duplicates:
        raise ValidationError(
            f"Feature names must be unique; found duplicate feature name(s): {duplicates}."
        )

    return cleaned_names


def validate_evaluated_mask(
    mask: Optional[Any],
    expected_shape: Tuple[int, int],
) -> Optional[np.ndarray]:
    """
    Validate evaluated-feature mask matching (n_instances, n_features).

    Parameters
    ----------
    mask : Optional[Any]
        Boolean array-like mask indicating which features were intentionally evaluated.
    expected_shape : Tuple[int, int]
        Shape of attribution matrix (n_instances, n_features).

    Returns
    -------
    Optional[np.ndarray]
        Boolean numpy array of shape (n_instances, n_features) or None.
    """
    if mask is None:
        return None

    try:
        np_mask = np.asarray(mask, dtype=bool)
    except (ValueError, TypeError) as exc:
        raise ValidationError(f"evaluated_mask could not be converted to boolean array: {exc}") from exc

    if np_mask.shape != expected_shape:
        raise ShapeMismatchError(
            f"evaluated_mask shape {np_mask.shape} does not match attribution shape {expected_shape}."
        )

    return np_mask
