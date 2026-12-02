"""Native explanation ingestion adapters for official SHAP and LIME libraries."""

from typing import Any, Dict, List, Optional, Sequence, Union
import numpy as np

from xai_auditor.core.batch import ExplanationBatch
from xai_auditor.core.exceptions import (
    ConfigurationError,
    ShapeMismatchError,
    ValidationError,
)
from xai_auditor.core.validation import validate_feature_names


def from_shap(
    explanation: Any,
    target_class: Optional[int] = None,
    feature_names: Optional[Sequence[str]] = None,
    metadata: Optional[Dict[str, Any]] = None,
) -> ExplanationBatch:
    """
    Ingest an official `shap.Explanation` object into a validated, immutable `ExplanationBatch`.

    Parameters
    ----------
    explanation : Any
        An official `shap.Explanation` instance (or object exposing `.values` and optional `.feature_names`).
    target_class : Optional[int]
        Class index to select when explanations are 3-dimensional multiclass attributions
        of shape (n_instances, n_features, n_classes).
        CRITICAL: In multiclass settings, this parameter is mandatory. It will NEVER
        silently default to class 0.
    feature_names : Optional[Sequence[str]]
        Explicit feature names override. If None, feature names will be extracted
        from `explanation.feature_names` or generated as 'feature_0', 'feature_1', etc.
    metadata : Optional[Dict[str, Any]]
        Optional additional metadata dictionary to store on the batch.

    Returns
    -------
    ExplanationBatch
        An immutable ExplanationBatch containing 2D attribution matrix (n_instances, n_features).

    Raises
    ------
    ValidationError
        If explanation is None, malformed, or if multiclass explanations lack explicit `target_class`.
    ShapeMismatchError
        If attribution array dimensions are invalid (e.g. 1D, >3D) or if `target_class` is out of bounds.
    """
    if explanation is None:
        raise ValidationError("explanation cannot be None.")

    # Extract raw values array from explanation
    if hasattr(explanation, "values"):
        raw_values = explanation.values
    elif isinstance(explanation, np.ndarray):
        raw_values = explanation
    else:
        raise ValidationError(
            f"Unsupported SHAP explanation type '{type(explanation).__name__}'. "
            f"Expected official shap.Explanation object with a .values attribute or numpy ndarray."
        )

    try:
        val_arr = np.asarray(raw_values, dtype=np.float64)
    except (ValueError, TypeError) as exc:
        raise ValidationError(f"SHAP explanation values could not be converted to float64: {exc}") from exc

    # Validate dimensionality
    if val_arr.ndim == 2:
        # Standard 2D attribution matrix: (n_instances, n_features)
        # e.g., regression or binary classification model outputting single score
        if target_class is not None:
            # User passed target_class for 2D attributions; validate type
            if not isinstance(target_class, (int, np.integer)):
                raise TypeError(f"target_class must be an integer, got {type(target_class).__name__}.")
            selected_target_class: Optional[int] = int(target_class)
        else:
            selected_target_class = None

        extracted_values = val_arr

    elif val_arr.ndim == 3:
        # 3D multiclass attribution matrix: (n_instances, n_features, n_classes)
        n_instances, n_features, n_classes = val_arr.shape

        if target_class is None:
            raise ValidationError(
                f"Multiclass SHAP explanation detected with 3-dimensional shape (n_instances={n_instances}, "
                f"n_features={n_features}, n_classes={n_classes}). "
                f"You must explicitly provide target_class (e.g. target_class=1) to select the evaluated class slice. "
                f"Implicitly defaulting to class index 0 is disallowed to prevent silent evaluation errors."
            )

        if not isinstance(target_class, (int, np.integer)):
            raise TypeError(f"target_class must be an integer, got {type(target_class).__name__}.")

        target_idx = int(target_class)
        if target_idx < 0 or target_idx >= n_classes:
            raise ShapeMismatchError(
                f"target_class index {target_idx} is out of bounds for multiclass SHAP explanation "
                f"with {n_classes} classes (valid range: [0, {n_classes - 1}])."
            )

        # Slice target class: (n_instances, n_features)
        extracted_values = val_arr[:, :, target_idx]
        selected_target_class = target_idx

    else:
        raise ShapeMismatchError(
            f"SHAP explanation values must be 2D (n_instances, n_features) or 3D (n_instances, n_features, n_classes). "
            f"Got {val_arr.ndim}D array with shape {val_arr.shape}."
        )

    # Resolve feature names
    resolved_feature_names: Optional[Sequence[str]] = feature_names
    if resolved_feature_names is None and hasattr(explanation, "feature_names") and explanation.feature_names is not None:
        resolved_feature_names = explanation.feature_names

    # Compile metadata
    meta = dict(metadata) if metadata is not None else {}
    if hasattr(explanation, "base_values"):
        try:
            bv = np.asarray(explanation.base_values)
            meta["base_values"] = bv.tolist() if bv.ndim <= 1 else bv.shape
        except Exception:
            pass

    return ExplanationBatch(
        values=extracted_values,
        feature_names=resolved_feature_names,
        explainer_name="shap",
        target_class=selected_target_class,
        evaluated_mask=None,  # Dense explainer: all features evaluated
        metadata=meta,
    )


def from_lime(
    explanations: Union[Any, Sequence[Any]],
    feature_names: Sequence[str],
    target_class: Optional[int] = None,
    metadata: Optional[Dict[str, Any]] = None,
) -> ExplanationBatch:
    """
    Ingest official LIME tabular explanation(s) into a validated, immutable `ExplanationBatch`.

    LIME produces sparse local surrogate explanations where only a subset of features
    are evaluated. This adapter maps evaluated feature weights into a dense (n_instances, n_features)
    matrix and constructs an explicit boolean `evaluated_mask` recording which features
    were intentionally evaluated. Features outside the surrogate subset are assigned mask=False.
    They are NOT silently interpreted as genuine zero attributions.

    Parameters
    ----------
    explanations : Union[Any, Sequence[Any]]
        A single official `lime.explanation.Explanation` instance or a sequence/list of them.
    feature_names : Sequence[str]
        Explicit list of feature names corresponding to the full feature dimension of the dataset.
        Mandatory because LIME explanations only contain evaluated features.
    target_class : Optional[int]
        Class label/index to extract. If None:
        - For single-class explanations, the available label is used.
        - For multiclass explanations with multiple available labels, an explicit target_class is required.
    metadata : Optional[Dict[str, Any]]
        Optional additional metadata dictionary to attach to the batch.

    Returns
    -------
    ExplanationBatch
        An immutable ExplanationBatch with `evaluated_mask` tracking evaluated features.

    Raises
    ------
    ValidationError
        If explanations or feature_names are invalid, or if multiclass explanations lack explicit target_class.
    ShapeMismatchError
        If feature counts or indices do not align with feature_names.
    """
    if explanations is None:
        raise ValidationError("explanations cannot be None.")

    if not feature_names:
        raise ValidationError(
            "feature_names is required for LIME ingestion to establish full feature identity and ordering."
        )

    # Normalize single explanation to sequence
    if not isinstance(explanations, (list, tuple)):
        # Check if single explanation object
        exp_list = [explanations]
    else:
        exp_list = list(explanations)

    if len(exp_list) == 0:
        raise ValidationError("explanations sequence must contain at least 1 explanation, got 0.")

    canonical_feature_names = tuple(str(f).strip() for f in feature_names)
    n_features = len(canonical_feature_names)
    n_instances = len(exp_list)

    # Build feature name-to-index lookup table for LIME feature string matching
    feature_index_map: Dict[str, int] = {name: idx for idx, name in enumerate(canonical_feature_names)}

    values_matrix = np.zeros((n_instances, n_features), dtype=np.float64)
    evaluated_mask_matrix = np.zeros((n_instances, n_features), dtype=bool)
    inferred_single_label: Optional[Any] = None

    for i, exp in enumerate(exp_list):
        if exp is None:
            raise ValidationError(f"Explanation at index {i} is None.")

        # Resolve available label / class in this LIME explanation
        # LIME explanations provide .available_labels() or .as_map()
        if hasattr(exp, "available_labels") and callable(exp.available_labels):
            avail_labels = list(exp.available_labels())
        elif hasattr(exp, "as_map") and callable(exp.as_map):
            avail_labels = list(exp.as_map().keys())
        else:
            raise ValidationError(
                f"Explanation at index {i} is not a valid LIME explanation object. "
                f"Missing .available_labels() or .as_map() method."
            )

        if len(avail_labels) == 0:
            raise ValidationError(f"LIME explanation at index {i} contains no available class labels.")

        if target_class is None:
            if len(avail_labels) == 1:
                selected_label = avail_labels[0]
                if inferred_single_label is None:
                    inferred_single_label = selected_label
                elif selected_label != inferred_single_label:
                    raise ValidationError(
                        f"Inconsistent target labels across single-label LIME explanations when target_class=None: "
                        f"explanation at index 0 targets label {inferred_single_label!r}, while explanation at "
                        f"index {i} targets label {selected_label!r}. Explicitly provide 'target_class' or ensure "
                        f"all explanations target the same class."
                    )
            else:
                raise ValidationError(
                    f"Multiclass LIME explanation at index {i} has multiple available labels {avail_labels}. "
                    f"You must explicitly provide target_class to select the class to audit. "
                    f"Implicit defaulting to an arbitrary label is disallowed."
                )
        else:
            if not isinstance(target_class, (int, np.integer)):
                raise TypeError(f"target_class must be an integer, got {type(target_class).__name__}.")
            selected_label = int(target_class)
            if selected_label not in avail_labels:
                raise ShapeMismatchError(
                    f"Specified target_class {selected_label} not found in available labels "
                    f"{avail_labels} for LIME explanation at index {i}."
                )

        # Extract feature attributions
        # Prefer exp.as_map()[selected_label] which provides [(feature_idx, weight), ...]
        exp_map = exp.as_map()
        if selected_label not in exp_map:
            raise ValidationError(
                f"Label {selected_label} not present in as_map() for LIME explanation at index {i}."
            )

        tuples_list = exp_map[selected_label]
        for item in tuples_list:
            if not isinstance(item, (tuple, list)) or len(item) != 2:
                raise ValidationError(
                    f"Malformed LIME feature attribution entry {item} at index {i}. Expected (feature_id, weight)."
                )

            feat_id, weight = item

            # Resolve feature index
            if isinstance(feat_id, (int, np.integer)):
                feat_idx = int(feat_id)
            elif isinstance(feat_id, str):
                # Attempt to match exact feature name or string key
                if feat_id in feature_index_map:
                    feat_idx = feature_index_map[feat_id]
                else:
                    # Check prefix matching for discretized feature rules (e.g. 'income <= 50.0')
                    matched = [idx for name, idx in feature_index_map.items() if name in feat_id]
                    if len(matched) == 1:
                        feat_idx = matched[0]
                    else:
                        raise ValidationError(
                            f"Could not unambiguously map LIME feature rule '{feat_id}' to feature names {canonical_feature_names}."
                        )
            else:
                raise ValidationError(f"Unsupported LIME feature identifier type '{type(feat_id).__name__}'.")

            if feat_idx < 0 or feat_idx >= n_features:
                raise ShapeMismatchError(
                    f"LIME feature index {feat_idx} is out of bounds for feature count {n_features}."
                )

            try:
                wt_float = float(weight)
            except (ValueError, TypeError) as exc:
                raise ValidationError(f"Could not convert LIME weight {weight} to float: {exc}") from exc

            values_matrix[i, feat_idx] = wt_float
            evaluated_mask_matrix[i, feat_idx] = True

    meta = dict(metadata) if metadata is not None else {}

    return ExplanationBatch(
        values=values_matrix,
        feature_names=canonical_feature_names,
        explainer_name="lime",
        target_class=int(target_class) if target_class is not None else None,
        evaluated_mask=evaluated_mask_matrix,
        metadata=meta,
    )
