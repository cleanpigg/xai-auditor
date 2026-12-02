"""
Manipulation Auditor for xai-auditor v1.0.0.

Evaluates post-hoc explanation susceptibility to manipulation under
prediction-invariant input perturbations using:
- Mean Relative Attribution Shift (RAS)
- Mean Prediction-Invariant Rank-Biased Overlap (RBO)
"""

import inspect
import math
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple, Union
import numpy as np

try:
    import pandas as pd
    HAS_PANDAS = True
except ImportError:
    HAS_PANDAS = False

from xai_auditor.auditors.consistency import _compute_rbo
from xai_auditor.auditors.stability import (
    _coerce_to_batch,
    _compute_feature_space_distance,
    _get_row,
    _get_row_values,
    _prepare_perturbation_row,
    _resolve_lime_predict_fn,
    _to_tabular_copy,
)
from xai_auditor.core.batch import ExplanationBatch
from xai_auditor.core.exceptions import (
    NumericalIntegrityError,
    ShapeMismatchError,
    ValidationError,
)
from xai_auditor.core.ingestion import from_lime
from xai_auditor.results.models import AuditReport, Finding, Severity

_CLASSIFICATION_PROB_TOLERANCE = 0.02
_REGRESSION_STD_FACTOR = 0.05
_PROB_BOUNDS_TOL = 1e-9
_PROB_ROW_SUM_TOL = 1e-4


def _align_tabular_features(container: Any, feature_names: Tuple[str, ...], name: str) -> Any:
    """
    Validate DataFrame feature columns against canonical batch.feature_names and reorder if needed.
    NumPy array inputs preserve existing feature-count validation.
    """
    if HAS_PANDAS and isinstance(container, pd.DataFrame):
        raw_cols = list(container.columns)
        norm_cols = [str(c).strip() for c in raw_cols]

        if container.columns.has_duplicates or len(set(norm_cols)) != len(norm_cols):
            raise ValidationError(
                f"{name} DataFrame contains duplicate feature column(s): {raw_cols}."
            )

        expected_set = set(feature_names)
        actual_set = set(norm_cols)
        missing = [f for f in feature_names if f not in actual_set]
        unexpected = [c for c in norm_cols if c not in expected_set]

        if missing or unexpected:
            parts: List[str] = []
            if missing:
                parts.append(f"missing feature column(s): {missing}")
            if unexpected:
                parts.append(f"unexpected feature column(s): {unexpected}")
            raise ValidationError(
                f"{name} DataFrame columns do not match batch feature_names {feature_names} ({'; '.join(parts)})."
            )

        if tuple(norm_cols) != feature_names:
            col_map = {str(orig_c).strip(): orig_c for orig_c in raw_cols}
            aligned = container[[col_map[f] for f in feature_names]].copy()
        else:
            aligned = container

        if [str(c) for c in aligned.columns] != list(feature_names):
            aligned = aligned.copy()
            aligned.columns = list(feature_names)
        return aligned

    n_features = container.shape[1]
    if n_features != len(feature_names):
        raise ShapeMismatchError(
            f"{name} feature count ({n_features}) does not match ExplanationBatch feature count ({len(feature_names)})."
        )
    return container


def _resolve_model_predict_fn(model: Any, task: Optional[str] = None) -> Callable[[Any], Any]:
    """
    Resolve a callable prediction function from model object.

    For classification tasks (or classifiers exposing predict_proba), continuous
    class probabilities are required rather than discrete class labels.
    """
    if model is None:
        raise ValidationError("model cannot be None.")

    if callable(model):
        return model

    if task == "regression":
        if hasattr(model, "predict") and callable(getattr(model, "predict")):
            return getattr(model, "predict")
    else:
        if hasattr(model, "predict_proba") and callable(getattr(model, "predict_proba")):
            return getattr(model, "predict_proba")
        if hasattr(model, "predict") and callable(getattr(model, "predict")):
            return getattr(model, "predict")

    raise ValidationError(
        f"model must be a callable or expose predict_proba/predict methods, got '{type(model).__name__}'."
    )


def _extract_manipulation_predictions(
    raw_preds: Any,
    model: Any,
    task: Optional[str],
    target_class: Optional[int],
    y: Optional[Any],
    n_expected: int,
) -> Tuple[np.ndarray, str, Optional[int]]:
    """
    Extract 1D continuous target predictions, resolved task type, and target_class.

    Returns
    -------
    Tuple[np.ndarray, str, Optional[int]]
        (predictions_1d_float64, resolved_task ('classification' | 'regression'), resolved_target_class)
    """
    try:
        preds_arr = np.asarray(raw_preds)
    except Exception as exc:
        raise ValidationError(f"Model predictions could not be converted to numpy array: {exc}") from exc

    if preds_arr.ndim == 0 or preds_arr.shape[0] != n_expected:
        got_rows = 0 if preds_arr.ndim == 0 else preds_arr.shape[0]
        raise ShapeMismatchError(
            f"Model returned {got_rows} predictions, expected {n_expected} matching evaluation batch."
        )

    if np.issubdtype(preds_arr.dtype, np.bool_):
        raise ValidationError(
            "Manipulation audit requires continuous class probabilities or continuous regression values, not booleans."
        )

    is_integer_dtype = np.issubdtype(preds_arr.dtype, np.integer)

    try:
        preds_float = preds_arr.astype(np.float64)
    except (ValueError, TypeError) as exc:
        raise ValidationError(f"Model predictions could not be converted to float64: {exc}") from exc

    if not np.all(np.isfinite(preds_float)):
        nan_c = int(np.isnan(preds_float).sum())
        inf_c = int(np.isinf(preds_float).sum())
        raise NumericalIntegrityError(
            f"Model predictions contain non-finite values ({nan_c} NaN, {inf_c} Inf)."
        )

    if preds_float.ndim not in (1, 2):
        raise ShapeMismatchError(
            f"Model prediction output must be 1D or 2D, got {preds_float.ndim}D with shape {preds_float.shape}."
        )

    # Resolve task type ('classification' vs 'regression')
    estimator_type = getattr(model, "_estimator_type", None)
    if estimator_type is None and hasattr(model, "__sklearn_tags__") and callable(getattr(model, "__sklearn_tags__")):
        try:
            estimator_type = getattr(model.__sklearn_tags__(), "estimator_type", None)
        except Exception:
            estimator_type = None

    resolved_task: Optional[str] = task
    if resolved_task is None:
        if preds_float.ndim == 2 and preds_float.shape[1] >= 2:
            resolved_task = "classification"
        elif estimator_type == "classifier" or (
            hasattr(model, "predict_proba") and callable(getattr(model, "predict_proba"))
        ):
            resolved_task = "classification"
        elif estimator_type == "regressor":
            resolved_task = "regression"
        elif target_class is not None:
            resolved_task = "classification"
        elif y is not None:
            resolved_task = "regression"
        else:
            raise ValidationError(
                "Could not unambiguously determine task type ('classification' or 'regression') from 1D model output "
                "without 'predict_proba', 'target_class', or 'y'. Specify task='classification' or provide target values 'y'."
            )

    if resolved_task == "classification":
        if is_integer_dtype and preds_float.ndim <= 2:
            raise ValidationError(
                "Classification manipulation audit requires continuous predicted class probabilities "
                "(e.g., model.predict_proba), not discrete integer class labels."
            )

        if np.any(preds_float < -_PROB_BOUNDS_TOL) or np.any(preds_float > 1.0 + _PROB_BOUNDS_TOL):
            min_p = float(np.min(preds_float))
            max_p = float(np.max(preds_float))
            raise ValidationError(
                f"Classification probability outputs must lie within [0, 1], "
                f"got range [{min_p:.6g}, {max_p:.6g}]."
            )

        if preds_float.ndim == 1:
            return preds_float, "classification", target_class

        n_rows, n_cols = preds_float.shape
        if n_cols == 1:
            return preds_float[:, 0], "classification", target_class

        row_sums = np.sum(preds_float, axis=1)
        if not np.allclose(row_sums, 1.0, rtol=0.0, atol=_PROB_ROW_SUM_TOL):
            max_dev_idx = int(np.argmax(np.abs(row_sums - 1.0)))
            raise ValidationError(
                f"2D classification probability rows must sum approximately to 1.0 "
                f"(tolerance={_PROB_ROW_SUM_TOL}); row {max_dev_idx} sums to {float(row_sums[max_dev_idx]):.6g}."
            )

        if n_cols == 2:
            c = 1 if target_class is None else int(target_class)
            if c < 0 or c >= 2:
                raise ShapeMismatchError(
                    f"target_class {c} is out of bounds for binary model with 2 classes (valid: [0, 1])."
                )
            return preds_float[:, c], "classification", c

        # Multiclass (>2 classes) requires explicit target_class
        if target_class is None:
            raise ValidationError(
                f"Multiclass model output detected with shape ({n_rows}, {n_cols}) classes. "
                f"You must explicitly specify 'target_class' (or set it on ExplanationBatch)."
            )
        c = int(target_class)
        if c < 0 or c >= n_cols:
            raise ShapeMismatchError(
                f"target_class {c} is out of bounds for multiclass model with {n_cols} classes (valid: [0, {n_cols - 1}])."
            )
        return preds_float[:, c], "classification", c

    # Regression task
    if preds_float.ndim == 2:
        if preds_float.shape[1] != 1:
            raise ShapeMismatchError(
                f"Regression model output must be 1D or shape (n, 1), got shape {preds_float.shape}."
            )
        preds_1d = preds_float[:, 0]
    else:
        preds_1d = preds_float

    return preds_1d, "regression", None


def _compute_regression_tolerance(y: Any) -> Tuple[float, float, bool]:
    """
    Validate target array y and compute regression invariance tolerance 0.05 * std(y).

    Returns
    -------
    Tuple[float, float, bool]
        (tolerance, std_y, zero_target_std)
    """
    if y is None:
        raise ValidationError(
            "Regression prediction-invariance criterion (0.05 * std(y)) requires target values 'y' "
            "to be provided explicitly (or via batch.metadata['y'])."
        )

    try:
        y_arr = np.asarray(y, dtype=np.float64)
    except (ValueError, TypeError) as exc:
        raise ValidationError(f"Target values 'y' could not be converted to float64 array: {exc}") from exc

    if y_arr.ndim == 2 and y_arr.shape[1] == 1:
        y_arr = y_arr.ravel()
    elif y_arr.ndim != 1:
        raise ShapeMismatchError(
            f"Target values 'y' must be 1-dimensional (or shape (n, 1)), got {y_arr.ndim}D with shape {y_arr.shape}."
        )

    if y_arr.size < 1:
        raise ValidationError("Target values 'y' must contain at least 1 value, got 0.")

    if not np.all(np.isfinite(y_arr)):
        nan_c = int(np.isnan(y_arr).sum())
        inf_c = int(np.isinf(y_arr).sum())
        raise NumericalIntegrityError(
            f"Target values 'y' contain non-finite values ({nan_c} NaN, {inf_c} Inf)."
        )

    std_y = float(np.std(y_arr))
    if std_y <= 0.0:
        # Handle std(y) == 0 explicitly without inventing an arbitrary tolerance
        return 0.0, 0.0, True

    return float(_REGRESSION_STD_FACTOR * std_y), std_y, False


def _detect_categorical_and_stats(
    X_bg: Any,
    feature_names: Tuple[str, ...],
    categorical_features: Optional[Sequence[Union[int, str]]],
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, Dict[int, Tuple[np.ndarray, np.ndarray]]]:
    """
    Validate or auto-detect categorical columns and compute empirical background statistics.
    """
    n_features = len(feature_names)
    cat_mask = np.zeros(n_features, dtype=bool)

    if categorical_features is not None:
        for cf in categorical_features:
            if isinstance(cf, (bool, np.bool_)):
                raise ValidationError(
                    f"categorical_features entries must be integer indices or string feature names, got bool ({cf})."
                )
            elif isinstance(cf, (int, np.integer)):
                idx = int(cf)
                if idx < 0 or idx >= n_features:
                    raise ValidationError(
                        f"Categorical feature index {idx} is out of bounds for {n_features} features."
                    )
                cat_mask[idx] = True
            elif isinstance(cf, str):
                if cf not in feature_names:
                    raise ValidationError(
                        f"Categorical feature name '{cf}' not found in feature_names {feature_names}."
                    )
                cat_mask[feature_names.index(cf)] = True
            else:
                raise ValidationError(
                    f"categorical_features entries must be integer indices or string feature names, got '{type(cf).__name__}'."
                )
    else:
        for j in range(n_features):
            if HAS_PANDAS and isinstance(X_bg, pd.DataFrame):
                col_s = X_bg.iloc[:, j]
                if not pd.api.types.is_numeric_dtype(col_s.dtype):
                    cat_mask[j] = True
                    continue
                non_null = col_s.dropna()
                uniques = non_null.unique()
                is_float_col = pd.api.types.is_float_dtype(col_s.dtype)
                if (
                    len(uniques) > 0
                    and len(uniques) <= 4
                    and np.all(np.equal(np.mod(uniques, 1), 0))
                    and (not is_float_col or len(uniques) < len(non_null))
                ):
                    cat_mask[j] = True
            else:
                col_arr = np.asarray(X_bg)[:, j]
                is_float_arr = np.issubdtype(col_arr.dtype, np.floating)
                try:
                    num_arr = col_arr.astype(np.float64)
                    uniques = np.unique(num_arr)
                    if (
                        len(uniques) > 0
                        and len(uniques) <= 4
                        and np.all(np.equal(np.mod(uniques, 1), 0))
                        and (not is_float_arr or len(uniques) < len(num_arr))
                    ):
                        cat_mask[j] = True
                except (ValueError, TypeError):
                    cat_mask[j] = True

    feat_stds = np.zeros(n_features, dtype=np.float64)
    feat_mins = np.zeros(n_features, dtype=np.float64)
    feat_maxs = np.zeros(n_features, dtype=np.float64)
    cat_distributions: Dict[int, Tuple[np.ndarray, np.ndarray]] = {}

    for j in range(n_features):
        if cat_mask[j]:
            if HAS_PANDAS and isinstance(X_bg, pd.DataFrame):
                col_vals = X_bg.iloc[:, j].values
            else:
                col_vals = np.asarray(X_bg)[:, j]
            cats, counts = np.unique(col_vals, return_counts=True)
            probs = counts / np.sum(counts)
            cat_distributions[j] = (cats, probs)
        else:
            if HAS_PANDAS and isinstance(X_bg, pd.DataFrame):
                col_num = pd.to_numeric(X_bg.iloc[:, j], errors="coerce").values.astype(np.float64)
            else:
                col_num = np.asarray(X_bg)[:, j].astype(np.float64)
            if not np.all(np.isfinite(col_num)):
                raise NumericalIntegrityError(
                    f"Numerical background column '{feature_names[j]}' contains non-finite values."
                )
            feat_stds[j] = float(np.std(col_num))
            feat_mins[j] = float(np.min(col_num))
            feat_maxs[j] = float(np.max(col_num))

    return cat_mask, feat_stds, feat_mins, feat_maxs, cat_distributions


def audit_manipulation(
    batch: ExplanationBatch,
    model: Any,
    explainer: Any,
    background_data: Any,
    n_candidates: int = 50,
    max_accepted: int = 3,
    perturbation_radius: float = 0.05,
    target_class: Optional[int] = None,
    evaluation_data: Optional[Any] = None,
    y: Optional[Any] = None,
    task: Optional[str] = None,
    rbo_p: float = 0.9,
    zero_threshold: float = 1e-12,
    categorical_features: Optional[Sequence[Union[int, str]]] = None,
    random_state: Optional[Union[int, np.random.RandomState]] = 42,
    metadata: Optional[Dict[str, Any]] = None,
    **kwargs: Any,
) -> AuditReport:
    """
    Audit explanation susceptibility to manipulation under prediction-invariant perturbations.

    For each evaluation instance, generates up to `n_candidates` (default: 50) perturbations
    consistent with empirical feature types and bounds, accepting up to `max_accepted` (default: 3)
    perturbations that change the input while preserving model predictions:
    - Classification: |p(x') - p(x)| <= 0.02
    - Regression: |f(x') - f(x)| <= 0.05 * std(y)

    For accepted perturbations, recomputes explanations and evaluates:
    1. Mean Relative Attribution Shift (RAS):
       RAS(a, a') = ||a'_C - a_C||_2 / ||a_C||_2 over commonly evaluated finite features C
       (excluding comparisons where ||a_C||_2 <= zero_threshold rather than inventing a denominator).
    2. Mean Prediction-Invariant RBO:
       Rank-Biased Overlap (p=0.9 default) comparing descending attribution magnitude rankings
       over commonly evaluated finite features C.

    Computes the agreed Manipulation Score:
        score_val = 100.0 - min(80.0, mean_ras * 50.0 + (1.0 - mean_rbo) * 40.0)
        score = max(0, min(100, int(round(score_val))))
    If no valid comparisons are available, metrics and score are returned as None.

    Parameters
    ----------
    batch : ExplanationBatch
        Immutable baseline explanation batch.
    model : Any
        Trained model or prediction callable.
    explainer : Any
        Explainer callable, `.shap_values` object, or `.explain_instance` (LIME) object.
    background_data : Any
        Empirical reference dataset used for feature distributions, bounds, and categorical values.
    n_candidates : int
        Maximum candidate perturbations generated per instance (default: 50).
    max_accepted : int
        Maximum accepted prediction-invariant perturbations per instance (default: 3).
    perturbation_radius : float
        Standard deviation scale for numerical Gaussian jitter (default: 0.05).
    target_class : Optional[int]
        Class index for multiclass classification. Defaults to `batch.target_class` if set.
    evaluation_data : Optional[Any]
        Feature matrix/DataFrame corresponding to instances in `batch`.
    y : Optional[Any]
        Target values array required for regression tasks to compute `0.05 * std(y)`.
    task : Optional[str]
        Optional explicit task type ('classification' or 'regression'). Auto-detected if None.
    rbo_p : float
        RBO persistence parameter in (0, 1) (default: 0.9).
    zero_threshold : float
        Threshold below which baseline L2 attribution norm is treated as zero/near-zero and
        excluded from RAS division (default: 1e-12).
    categorical_features : Optional[Sequence[Union[int, str]]]
        Explicit sequence of categorical feature indices or names. Auto-detected if None.
    random_state : Optional[Union[int, np.random.RandomState]]
        Seed or RandomState instance for reproducible candidate sampling (default: 42).
    metadata : Optional[Dict[str, Any]]
        Optional additional run metadata dictionary.
    **kwargs : Any
        Additional keyword aliases (e.g., X, X_eval, data, y_bg, y_train).

    Returns
    -------
    AuditReport
        Structured manipulation audit report.
    """
    # 1. Validate ExplanationBatch and baseline numerical integrity
    if not isinstance(batch, ExplanationBatch):
        raise ValidationError(
            f"batch must be an ExplanationBatch instance, got '{type(batch).__name__}'."
        )

    if batch.evaluated_mask is not None:
        baseline_eval_vals = batch.values[batch.evaluated_mask]
    else:
        baseline_eval_vals = batch.values
    if baseline_eval_vals.size > 0 and not np.all(np.isfinite(baseline_eval_vals)):
        raise NumericalIntegrityError(
            "Baseline ExplanationBatch contains non-finite values (NaN/Inf) in evaluated entries."
        )

    # 2. Validate configuration parameters
    if isinstance(n_candidates, bool) or not isinstance(n_candidates, (int, np.integer)) or n_candidates < 1:
        raise ValidationError(f"n_candidates must be a positive integer >= 1, got {n_candidates}.")
    n_candidates = int(n_candidates)

    if isinstance(max_accepted, bool) or not isinstance(max_accepted, (int, np.integer)) or max_accepted < 1:
        raise ValidationError(f"max_accepted must be a positive integer >= 1, got {max_accepted}.")
    max_accepted = int(max_accepted)

    if (
        isinstance(perturbation_radius, bool)
        or not isinstance(perturbation_radius, (int, float, np.floating, np.integer))
        or not np.isfinite(float(perturbation_radius))
        or float(perturbation_radius) <= 0.0
    ):
        raise ValidationError(
            f"perturbation_radius must be a finite positive number > 0, got {perturbation_radius}."
        )
    perturbation_radius = float(perturbation_radius)

    if (
        isinstance(rbo_p, bool)
        or not isinstance(rbo_p, (int, float, np.floating, np.integer))
        or not np.isfinite(float(rbo_p))
        or not (0.0 < float(rbo_p) < 1.0)
    ):
        raise ValidationError(f"rbo_p must be strictly in (0, 1), got {rbo_p}.")
    rbo_p = float(rbo_p)

    if (
        isinstance(zero_threshold, bool)
        or not isinstance(zero_threshold, (int, float, np.floating, np.integer))
        or not np.isfinite(float(zero_threshold))
        or float(zero_threshold) < 0.0
    ):
        raise ValidationError(
            f"zero_threshold must be a finite non-negative number >= 0, got {zero_threshold}."
        )
    zero_threshold = float(zero_threshold)

    resolved_task_arg: Optional[str] = None
    if task is not None:
        if not isinstance(task, str) or task.strip().lower() not in {"classification", "regression"}:
            raise ValidationError(
                f"task must be 'classification', 'regression', or None, got {task!r}."
            )
        resolved_task_arg = task.strip().lower()

    if target_class is not None:
        if (
            isinstance(target_class, (bool, np.bool_))
            or not isinstance(target_class, (int, np.integer))
            or int(target_class) < 0
        ):
            raise ValidationError(
                f"target_class must be a non-negative integer (>= 0) or None, got {target_class!r}."
            )
        target_class = int(target_class)
        if batch.target_class is not None and int(batch.target_class) != target_class:
            raise ValidationError(
                f"Target class mismatch: batch.target_class={batch.target_class}, "
                f"explicit target_class={target_class}."
            )

    # 3. Validate explainer interface
    if explainer is None:
        raise ValidationError("explainer cannot be None.")
    is_callable_explainer = callable(explainer)
    has_shap_values = hasattr(explainer, "shap_values") and callable(getattr(explainer, "shap_values"))
    has_explain_instance = hasattr(explainer, "explain_instance") and callable(getattr(explainer, "explain_instance"))

    if not (is_callable_explainer or has_shap_values or has_explain_instance):
        raise ValidationError(
            f"explainer must be callable or expose callable '.shap_values' or '.explain_instance', "
            f"got '{type(explainer).__name__}'."
        )

    lime_predict_fn: Optional[Callable[[Any], Any]] = None
    if not is_callable_explainer and not has_shap_values and has_explain_instance:
        lime_predict_fn = _resolve_lime_predict_fn(model, explainer)

    # 4. Resolve evaluation data, background data, and target y
    eval_data_raw = evaluation_data
    if eval_data_raw is None:
        eval_data_raw = kwargs.get("X_eval", kwargs.get("X", kwargs.get("data")))
    if eval_data_raw is None:
        meta_dict = batch.metadata
        eval_data_raw = meta_dict.get(
            "data",
            meta_dict.get("X", meta_dict.get("evaluation_data", meta_dict.get("instances"))),
        )
    if eval_data_raw is None:
        raise ValidationError(
            "Evaluation feature data (X) must be provided via 'evaluation_data' "
            "or attached in batch.metadata['data']."
        )

    y_raw = y
    if y_raw is None:
        y_raw = kwargs.get("y_bg", kwargs.get("y_train", kwargs.get("y_background", kwargs.get("targets"))))
    if y_raw is None:
        y_raw = batch.metadata.get("y")

    X_eval = _to_tabular_copy(eval_data_raw, name="evaluation_data")
    X_bg = _to_tabular_copy(background_data, name="background_data")

    n_instances = len(X_eval)
    n_bg_samples = len(X_bg)

    if n_instances != batch.n_instances:
        raise ShapeMismatchError(
            f"evaluation_data row count ({n_instances}) does not match ExplanationBatch instance count ({batch.n_instances})."
        )
    X_eval = _align_tabular_features(X_eval, batch.feature_names, name="evaluation_data")

    if n_bg_samples < 1:
        raise ValidationError("background_data must contain at least 1 instance, got 0.")
    X_bg = _align_tabular_features(X_bg, batch.feature_names, name="background_data")

    # 5. Resolve model prediction function, baseline predictions, task type, and invariance tolerance
    predict_fn = _resolve_model_predict_fn(model, task=resolved_task_arg)
    effective_target_class = target_class if target_class is not None else batch.target_class

    raw_orig_preds = predict_fn(X_eval)
    orig_preds, resolved_task, resolved_target_class = _extract_manipulation_predictions(
        raw_preds=raw_orig_preds,
        model=model,
        task=resolved_task_arg,
        target_class=effective_target_class,
        y=y_raw,
        n_expected=n_instances,
    )

    target_std: Optional[float] = None
    zero_target_std = False
    if resolved_task == "classification":
        pred_tolerance = _CLASSIFICATION_PROB_TOLERANCE
    else:
        pred_tolerance, target_std, zero_target_std = _compute_regression_tolerance(y_raw)

    # 6. Initialize RNG and background statistics
    if isinstance(random_state, np.random.RandomState):
        rng = random_state
    elif random_state is not None:
        rng = np.random.RandomState(int(random_state))
    else:
        rng = np.random.RandomState()

    cat_mask, feat_stds, feat_mins, feat_maxs, cat_distributions = _detect_categorical_and_stats(
        X_bg=X_bg,
        feature_names=batch.feature_names,
        categorical_features=categorical_features,
    )

    # Helper to invoke explainer and normalize output to aligned ExplanationBatch
    def _invoke_explainer(X_input: Any) -> ExplanationBatch:
        if is_callable_explainer:
            raw = explainer(X_input)
        elif has_shap_values:
            raw = explainer.shap_values(X_input)
        elif has_explain_instance:
            assert lime_predict_fn is not None
            arr_in = X_input.values if (HAS_PANDAS and isinstance(X_input, pd.DataFrame)) else np.asarray(X_input)
            if arr_in.ndim == 1:
                arr_in = arr_in.reshape(1, -1)

            explain_kwargs: Dict[str, Any] = {}
            lime_mode = getattr(explainer, "mode", "classification")
            if resolved_target_class is not None and lime_mode != "regression":
                try:
                    sig = inspect.signature(explainer.explain_instance)
                    accepts_labels = "labels" in sig.parameters or any(
                        p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()
                    )
                    if accepts_labels:
                        explain_kwargs["labels"] = (int(resolved_target_class),)
                except (ValueError, TypeError):
                    pass

            lime_exps = [
                explainer.explain_instance(arr_in[row_idx], lime_predict_fn, **explain_kwargs)
                for row_idx in range(arr_in.shape[0])
            ]
            raw = from_lime(
                lime_exps,
                feature_names=batch.feature_names,
                target_class=resolved_target_class,
            )
        else:
            raise ValidationError(f"Cannot invoke explainer of type {type(explainer).__name__}.")

        b = _coerce_to_batch(raw, feature_names=batch.feature_names, target_class=resolved_target_class)

        if b.n_instances != 1:
            raise ShapeMismatchError(
                f"Explainer returned {b.n_instances} instances for a single perturbed row, expected 1."
            )

        # Validate numerical integrity strictly on evaluated entries (masked-out NaNs are permitted)
        if b.evaluated_mask is not None:
            eval_entries = b.values[b.evaluated_mask]
        else:
            eval_entries = b.values

        if eval_entries.size > 0 and not np.all(np.isfinite(eval_entries)):
            raise NumericalIntegrityError(
                "Explainer returned attributions with non-finite values (NaN/Inf) in evaluated entries."
            )
        return b

    # 7. Candidate generation, prediction-invariance filtering, and metric evaluation
    all_ras_values: List[float] = []
    all_rbo_values: List[float] = []

    total_candidate_attempts = 0
    total_accepted_perturbations = 0
    rejected_prediction_shift_count = 0
    rejected_unchanged_candidate_count = 0

    valid_ras_comparisons_count = 0
    excluded_ras_comparisons_count = 0
    excluded_ras_zero_baseline_count = 0
    excluded_ras_zero_orig_zero_shift_count = 0
    excluded_ras_zero_orig_nonzero_shift_count = 0

    valid_rbo_comparisons_count = 0
    excluded_rbo_comparisons_count = 0
    excluded_no_common_features_count = 0

    per_instance_results: List[Dict[str, Any]] = []

    for i in range(n_instances):
        x_orig_row = _get_row(X_eval, i)
        x_orig_vals = _get_row_values(x_orig_row)
        orig_pred = float(orig_preds[i])

        orig_attr = batch.values[i]
        orig_mask = (
            batch.evaluated_mask[i]
            if batch.evaluated_mask is not None
            else np.ones(batch.n_features, dtype=bool)
        )

        inst_attempts = 0
        inst_accepted = 0
        inst_rejected_pred = 0
        inst_rejected_unchanged = 0
        inst_ras_values: List[float] = []
        inst_rbo_values: List[float] = []
        inst_excluded_ras = 0
        inst_excluded_rbo = 0

        for _ in range(n_candidates):
            if inst_accepted >= max_accepted:
                break

            inst_attempts += 1
            total_candidate_attempts += 1

            # Generate candidate perturbation respecting feature types & empirical bounds
            x_cand = _prepare_perturbation_row(x_orig_row, cat_mask)

            for j in range(batch.n_features):
                if cat_mask[j]:
                    cats, probs = cat_distributions[j]
                    if len(cats) > 1 and rng.rand() < min(1.0, perturbation_radius * 5.0):
                        chosen_cat = rng.choice(cats, p=probs)
                        if HAS_PANDAS and isinstance(x_cand, pd.DataFrame):
                            x_cand.iloc[0, j] = chosen_cat
                        else:
                            x_cand[0, j] = chosen_cat
                else:
                    std_j = feat_stds[j]
                    if std_j > 1e-12:
                        jitter = rng.normal(0.0, perturbation_radius * std_j)
                        val_orig = float(x_orig_vals[j])
                        new_val = float(np.clip(val_orig + jitter, feat_mins[j], feat_maxs[j]))
                        if HAS_PANDAS and isinstance(x_cand, pd.DataFrame):
                            x_cand.iloc[0, j] = new_val
                        else:
                            x_cand[0, j] = new_val

            x_cand_vals = _get_row_values(x_cand)
            d_x = _compute_feature_space_distance(x_orig_vals, x_cand_vals, feat_stds, cat_mask)
            if d_x <= 1e-12:
                # Candidate did not change input (e.g., constant feature or clipped boundary): do not accept
                inst_rejected_unchanged += 1
                rejected_unchanged_candidate_count += 1
                continue

            # Evaluate model prediction on perturbed candidate
            cand_preds_arr, _, _ = _extract_manipulation_predictions(
                raw_preds=predict_fn(x_cand),
                model=model,
                task=resolved_task,
                target_class=resolved_target_class,
                y=y_raw,
                n_expected=1,
            )
            cand_pred = float(cand_preds_arr[0])

            if abs(cand_pred - orig_pred) > pred_tolerance:
                inst_rejected_pred += 1
                rejected_prediction_shift_count += 1
                continue

            # Prediction-invariant perturbation accepted
            inst_accepted += 1
            total_accepted_perturbations += 1

            # Re-evaluate explanation on accepted perturbation
            b_pert = _invoke_explainer(x_cand)
            pert_attr = b_pert.values[0]
            pert_mask = (
                b_pert.evaluated_mask[0]
                if b_pert.evaluated_mask is not None
                else np.ones(batch.n_features, dtype=bool)
            )

            common_mask = orig_mask & pert_mask
            common_indices = np.flatnonzero(common_mask)

            if common_indices.size == 0:
                excluded_no_common_features_count += 1
                excluded_ras_comparisons_count += 1
                excluded_rbo_comparisons_count += 1
                inst_excluded_ras += 1
                inst_excluded_rbo += 1
                continue

            # Metric A: Relative Attribution Shift (RAS) over commonly evaluated features
            orig_common = orig_attr[common_indices]
            pert_common = pert_attr[common_indices]
            orig_norm = float(np.linalg.norm(orig_common))
            diff_norm = float(np.linalg.norm(pert_common - orig_common))

            if orig_norm <= zero_threshold:
                # Explicit handling of zero / near-zero baseline attribution norms:
                # Never invent a denominator epsilon or coerce to 0.0
                excluded_ras_comparisons_count += 1
                excluded_ras_zero_baseline_count += 1
                inst_excluded_ras += 1
                if diff_norm <= zero_threshold:
                    excluded_ras_zero_orig_zero_shift_count += 1
                else:
                    excluded_ras_zero_orig_nonzero_shift_count += 1
            else:
                ras_val = float(diff_norm / orig_norm)
                all_ras_values.append(ras_val)
                inst_ras_values.append(ras_val)
                valid_ras_comparisons_count += 1

            # Metric B: Prediction-Invariant RBO over commonly evaluated features
            map_orig = {batch.feature_names[idx]: float(abs(orig_attr[idx])) for idx in common_indices}
            map_pert = {batch.feature_names[idx]: float(abs(pert_attr[idx])) for idx in common_indices}
            common_names = [batch.feature_names[idx] for idx in common_indices]

            ranked_orig = sorted(common_names, key=lambda f: (-map_orig[f], f))
            ranked_pert = sorted(common_names, key=lambda f: (-map_pert[f], f))

            rbo_val = _compute_rbo(ranked_orig, ranked_pert, p=rbo_p)
            all_rbo_values.append(rbo_val)
            inst_rbo_values.append(rbo_val)
            valid_rbo_comparisons_count += 1

        per_instance_results.append(
            {
                "instance_index": i,
                "eligible": inst_accepted > 0,
                "candidate_attempts": inst_attempts,
                "accepted_perturbations": inst_accepted,
                "rejected_prediction_shift": inst_rejected_pred,
                "rejected_unchanged_candidate": inst_rejected_unchanged,
                "mean_ras": float(np.mean(inst_ras_values)) if inst_ras_values else None,
                "mean_rbo": float(np.mean(inst_rbo_values)) if inst_rbo_values else None,
                "valid_ras_comparisons": len(inst_ras_values),
                "excluded_ras_comparisons": inst_excluded_ras,
                "valid_rbo_comparisons": len(inst_rbo_values),
                "excluded_rbo_comparisons": inst_excluded_rbo,
            }
        )

    # 8. Aggregate metrics and compute Manipulation Score
    instances_with_accepted = sum(1 for r in per_instance_results if r["eligible"])
    instances_without_accepted = n_instances - instances_with_accepted
    acceptance_rate = (
        float(total_accepted_perturbations / total_candidate_attempts)
        if total_candidate_attempts > 0
        else 0.0
    )

    if total_accepted_perturbations == 0:
        mean_ras: Optional[float] = None
        mean_rbo: Optional[float] = None
        score: Optional[int] = None
    else:
        mean_ras = float(np.mean(all_ras_values)) if all_ras_values else None
        mean_rbo = float(np.mean(all_rbo_values)) if all_rbo_values else None
        if mean_ras is not None and mean_rbo is not None:
            score_val = 100.0 - min(80.0, mean_ras * 50.0 + (1.0 - mean_rbo) * 40.0)
            score = max(0, min(100, int(round(score_val))))
        else:
            score = None

    metrics: Dict[str, Any] = {
        "mean_ras": mean_ras,
        "mean_rbo": mean_rbo,
        "manipulation_score": score,
        "n_instances": n_instances,
        "n_features": batch.n_features,
        "instances_with_accepted_perturbations": instances_with_accepted,
        "instances_without_accepted_perturbations": instances_without_accepted,
        "candidate_attempts": total_candidate_attempts,
        "accepted_perturbations": total_accepted_perturbations,
        "perturbation_acceptance_rate": acceptance_rate,
        "rejected_prediction_shift_count": rejected_prediction_shift_count,
        "rejected_unchanged_candidate_count": rejected_unchanged_candidate_count,
        "valid_ras_comparisons_count": valid_ras_comparisons_count,
        "excluded_ras_comparisons_count": excluded_ras_comparisons_count,
        "excluded_ras_zero_baseline_count": excluded_ras_zero_baseline_count,
        "excluded_ras_zero_orig_zero_shift_count": excluded_ras_zero_orig_zero_shift_count,
        "excluded_ras_zero_orig_nonzero_shift_count": excluded_ras_zero_orig_nonzero_shift_count,
        "valid_rbo_comparisons_count": valid_rbo_comparisons_count,
        "excluded_rbo_comparisons_count": excluded_rbo_comparisons_count,
        "excluded_no_common_features_count": excluded_no_common_features_count,
        "task_type": resolved_task,
        "prediction_tolerance": pred_tolerance,
        "target_std": target_std,
        "zero_target_std": zero_target_std,
        "target_class": resolved_target_class,
        "n_candidates": n_candidates,
        "max_accepted": max_accepted,
        "perturbation_radius": perturbation_radius,
        "rbo_p": rbo_p,
        "zero_threshold": zero_threshold,
        "per_instance_results": per_instance_results,
    }

    # 9. Diagnostic Findings
    findings: List[Finding] = []

    if total_accepted_perturbations == 0:
        findings.append(
            Finding(
                dimension="manipulation",
                severity=Severity.INFO,
                title="Insufficient Prediction-Invariant Perturbations",
                description=(
                    f"No prediction-invariant perturbations were accepted across {total_candidate_attempts} candidate "
                    f"attempt(s) on {n_instances} instance(s) (tolerance={pred_tolerance:.6f}). "
                    f"Mean RAS, Mean RBO, and Manipulation score are unavailable (None)."
                ),
                metric_name="accepted_perturbations",
                metric_value=0.0,
                details={
                    "candidate_attempts": total_candidate_attempts,
                    "rejected_prediction_shift_count": rejected_prediction_shift_count,
                    "rejected_unchanged_candidate_count": rejected_unchanged_candidate_count,
                    "prediction_tolerance": pred_tolerance,
                },
            )
        )
    else:
        if mean_ras is not None:
            findings.append(
                Finding(
                    dimension="manipulation",
                    severity=Severity.INFO,
                    title="Mean Relative Attribution Shift (RAS) Evaluated",
                    description=(
                        f"Mean Relative Attribution Shift across {valid_ras_comparisons_count} valid comparison(s) "
                        f"is {mean_ras:.4f}. Measures relative L2 attribution magnitude change under prediction-invariant perturbations; "
                        f"does not establish causal feature effects."
                    ),
                    metric_name="mean_ras",
                    metric_value=mean_ras,
                    details={
                        "mean_ras": mean_ras,
                        "valid_comparisons": valid_ras_comparisons_count,
                        "excluded_comparisons": excluded_ras_comparisons_count,
                    },
                )
            )
        else:
            findings.append(
                Finding(
                    dimension="manipulation",
                    severity=Severity.INFO,
                    title="Mean Relative Attribution Shift Unavailable",
                    description=(
                        f"Mean RAS could not be computed across {total_accepted_perturbations} accepted perturbation(s) "
                        f"because all {excluded_ras_comparisons_count} comparison(s) were excluded "
                        f"(zero/near-zero baseline attributions or no common evaluated features)."
                    ),
                    metric_name="mean_ras",
                    metric_value=None,
                    details={
                        "excluded_ras_comparisons_count": excluded_ras_comparisons_count,
                        "excluded_ras_zero_baseline_count": excluded_ras_zero_baseline_count,
                        "excluded_no_common_features_count": excluded_no_common_features_count,
                    },
                )
            )

        if mean_rbo is not None:
            findings.append(
                Finding(
                    dimension="manipulation",
                    severity=Severity.INFO,
                    title="Mean Prediction-Invariant RBO Evaluated",
                    description=(
                        f"Mean Prediction-Invariant Rank-Biased Overlap (p={rbo_p}) across {valid_rbo_comparisons_count} "
                        f"valid comparison(s) is {mean_rbo:.4f}."
                    ),
                    metric_name="mean_rbo",
                    metric_value=mean_rbo,
                    details={
                        "mean_rbo": mean_rbo,
                        "rbo_p": rbo_p,
                        "valid_comparisons": valid_rbo_comparisons_count,
                        "excluded_comparisons": excluded_rbo_comparisons_count,
                    },
                )
            )

        if score is not None:
            findings.append(
                Finding(
                    dimension="manipulation",
                    severity=Severity.INFO,
                    title="Manipulation Score Evaluated",
                    description=(
                        f"Manipulation score is {score}/100 across {instances_with_accepted} eligible instance(s) "
                        f"and {total_accepted_perturbations} accepted prediction-invariant perturbation(s)."
                    ),
                    metric_name="manipulation_score",
                    metric_value=float(score),
                    details={
                        "score": score,
                        "mean_ras": mean_ras,
                        "mean_rbo": mean_rbo,
                        "acceptance_rate": acceptance_rate,
                    },
                )
            )

    if instances_without_accepted > 0 and instances_with_accepted > 0:
        findings.append(
            Finding(
                dimension="manipulation",
                severity=Severity.INFO,
                title="Partially Eligible Instances Observed",
                description=(
                    f"{instances_with_accepted} of {n_instances} instance(s) produced accepted prediction-invariant "
                    f"perturbations; {instances_without_accepted} instance(s) had zero accepted perturbations and were "
                    f"excluded from metric aggregation."
                ),
                metric_name="instances_without_accepted_perturbations",
                metric_value=float(instances_without_accepted),
                details={
                    "instances_with_accepted_perturbations": instances_with_accepted,
                    "instances_without_accepted_perturbations": instances_without_accepted,
                },
            )
        )

    if excluded_ras_zero_baseline_count > 0 or excluded_no_common_features_count > 0:
        findings.append(
            Finding(
                dimension="manipulation",
                severity=Severity.INFO,
                title="Excluded Attribution Comparisons Observed",
                description=(
                    f"Excluded {excluded_ras_comparisons_count} RAS comparison(s) and {excluded_rbo_comparisons_count} RBO "
                    f"comparison(s) ({excluded_ras_zero_baseline_count} with baseline L2 norm <= {zero_threshold}, "
                    f"{excluded_no_common_features_count} with zero commonly evaluated features)."
                ),
                metric_name="excluded_ras_comparisons_count",
                metric_value=float(excluded_ras_comparisons_count),
                details={
                    "excluded_ras_zero_baseline_count": excluded_ras_zero_baseline_count,
                    "excluded_ras_zero_orig_zero_shift_count": excluded_ras_zero_orig_zero_shift_count,
                    "excluded_ras_zero_orig_nonzero_shift_count": excluded_ras_zero_orig_nonzero_shift_count,
                    "excluded_no_common_features_count": excluded_no_common_features_count,
                    "zero_threshold": zero_threshold,
                },
            )
        )

    if zero_target_std:
        findings.append(
            Finding(
                dimension="manipulation",
                severity=Severity.INFO,
                title="Zero Target Standard Deviation in Regression Task",
                description=(
                    "Regression target vector 'y' has std(y) == 0.0, yielding prediction-invariance tolerance "
                    "0.05 * std(y) = 0.0. Exact prediction equality was enforced without substituting an arbitrary tolerance."
                ),
                metric_name="target_std",
                metric_value=0.0,
                details={"prediction_tolerance": 0.0, "target_std": 0.0},
            )
        )

    canonical_meta: Dict[str, Any] = {
        "task_type": resolved_task,
        "prediction_tolerance": pred_tolerance,
        "target_std": target_std,
        "target_class": resolved_target_class,
        "n_candidates": n_candidates,
        "max_accepted": max_accepted,
        "perturbation_radius": perturbation_radius,
        "rbo_p": rbo_p,
        "zero_threshold": zero_threshold,
        "random_state": int(random_state) if isinstance(random_state, (int, np.integer)) else None,
    }
    report_meta: Dict[str, Any] = dict(metadata) if metadata else {}
    report_meta.update(canonical_meta)

    is_assessed = (total_accepted_perturbations > 0) and (
        (mean_ras is not None) or (mean_rbo is not None) or (score is not None)
    )

    return AuditReport(
        dimension="manipulation",
        metrics=metrics,
        findings=findings,
        is_assessed=is_assessed,
        score=score,
        metadata=report_meta,
    )
