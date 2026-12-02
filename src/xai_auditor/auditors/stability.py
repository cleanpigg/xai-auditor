"""
Stability Auditor for xai-auditor v1.0.0.

Evaluates post-hoc explanation stability under bounded input perturbations
(Empirical Local Lipschitz Sensitivity) and isolates inherent explainer
Monte Carlo sampling variability (Explainer Sampling Variance).
"""

import inspect
import math
from typing import Any, Callable, Dict, List, Optional, Sequence, Set, Tuple, Union
import numpy as np

try:
    import pandas as pd
    HAS_PANDAS = True
except ImportError:
    HAS_PANDAS = False

from xai_auditor.core.batch import ExplanationBatch
from xai_auditor.core.exceptions import (
    NumericalIntegrityError,
    ShapeMismatchError,
    ValidationError,
)
from xai_auditor.core.ingestion import from_lime, from_shap
from xai_auditor.results.models import AuditReport, Finding, Severity


def _to_tabular_copy(data: Any, name: str) -> Any:
    """Validate and return safe copy of tabular container."""
    if data is None:
        raise ValidationError(f"{name} cannot be None.")

    if HAS_PANDAS and isinstance(data, pd.DataFrame):
        return data.copy()

    try:
        arr = np.asarray(data)
    except Exception as exc:
        raise ValidationError(f"{name} could not be converted to an array: {exc}") from exc

    if arr.ndim != 2:
        raise ShapeMismatchError(
            f"{name} must be a 2-dimensional dataset (n_instances, n_features), got {arr.ndim}D with shape {arr.shape}."
        )

    return arr.copy()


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


def _get_row(container: Any, idx: int) -> Any:
    """Extract a single row from container preserving DataFrame/array structure."""
    if HAS_PANDAS and isinstance(container, pd.DataFrame):
        return container.iloc[[idx]].copy()
    return container[idx : idx + 1].copy()


def _get_row_values(row_container: Any) -> np.ndarray:
    """Extract 1D array of values from a single row container."""
    if HAS_PANDAS and isinstance(row_container, pd.DataFrame):
        return row_container.iloc[0].values
    return np.asarray(row_container)[0]


def _prepare_perturbation_row(x_row: Any, cat_mask: np.ndarray) -> Any:
    """
    Create a mutable copy of a single evaluation row suitable for floating-point
    numerical perturbations without truncating integer arrays or corrupting categoricals.
    """
    if HAS_PANDAS and isinstance(x_row, pd.DataFrame):
        x_pert = x_row.copy()
        for j in range(x_pert.shape[1]):
            if not cat_mask[j] and pd.api.types.is_integer_dtype(x_pert.dtypes.iloc[j]):
                col_name = x_pert.columns[j]
                x_pert[col_name] = x_pert[col_name].astype(np.float64)
        return x_pert

    arr = np.asarray(x_row)
    if np.issubdtype(arr.dtype, np.number) or np.issubdtype(arr.dtype, np.bool_):
        return np.asarray(arr, dtype=np.float64).copy()
    return np.copy(arr)


def _resolve_lime_predict_fn(model: Any, explainer: Any) -> Callable[[Any], Any]:
    """Resolve prediction callable required by LIME's explain_instance interface."""
    if model is None:
        raise ValidationError(
            "A trained 'model' or prediction callable is required when using an explainer with '.explain_instance' (e.g., LIME)."
        )
    if callable(model):
        return model
    mode = getattr(explainer, "mode", "classification")
    if mode == "regression" and hasattr(model, "predict") and callable(getattr(model, "predict")):
        return getattr(model, "predict")
    if hasattr(model, "predict_proba") and callable(getattr(model, "predict_proba")):
        return getattr(model, "predict_proba")
    if hasattr(model, "predict") and callable(getattr(model, "predict")):
        return getattr(model, "predict")
    raise ValidationError(
        f"model must be callable or expose predict_proba/predict for LIME explain_instance, got '{type(model).__name__}'."
    )


def _coerce_to_batch(
    raw_output: Any,
    feature_names: Tuple[str, ...],
    target_class: Optional[int] = None,
) -> ExplanationBatch:
    """
    Convert raw explainer output into a validated ExplanationBatch.

    Supports ExplanationBatch, shap.Explanation, single or list of Lime explanations, or ndarray.
    """
    if isinstance(raw_output, ExplanationBatch):
        # Validate target_class consistency if specified
        if (
            target_class is not None
            and raw_output.target_class is not None
            and int(raw_output.target_class) != int(target_class)
        ):
            raise ValidationError(
                f"Explainer returned ExplanationBatch with target_class={raw_output.target_class}, "
                f"expected target_class={target_class}."
            )
        # Validate feature count
        if raw_output.n_features != len(feature_names):
            raise ShapeMismatchError(
                f"Explainer returned ExplanationBatch with {raw_output.n_features} features, "
                f"expected {len(feature_names)}."
            )
        # Check if feature names match or need alignment
        if raw_output.feature_names != feature_names:
            # Re-align by feature name if set of names is identical
            if set(raw_output.feature_names) == set(feature_names):
                order = [raw_output.feature_names.index(fn) for fn in feature_names]
                aligned_vals = raw_output.values[:, order]
                aligned_mask = raw_output.evaluated_mask[:, order] if raw_output.evaluated_mask is not None else None
                return ExplanationBatch(
                    values=aligned_vals,
                    feature_names=feature_names,
                    explainer_name=raw_output.explainer_name,
                    target_class=raw_output.target_class,
                    evaluated_mask=aligned_mask,
                )
            else:
                raise ValidationError(
                    f"Explainer output feature names do not match expected feature names.\n"
                    f"Got: {raw_output.feature_names}\nExpected: {feature_names}"
                )
        return raw_output

    # Check for official shap.Explanation object without swallowing genuine ingestion/validation errors
    is_shap_explanation = (
        hasattr(raw_output, "values")
        and not callable(getattr(raw_output, "values"))
        and not isinstance(raw_output, (np.ndarray, dict))
        and not (HAS_PANDAS and isinstance(raw_output, (pd.DataFrame, pd.Series)))
    )
    if is_shap_explanation:
        return from_shap(raw_output, target_class=target_class, feature_names=feature_names)

    # Check for single or list LIME explanation objects
    is_single_lime = hasattr(raw_output, "as_map") or hasattr(raw_output, "as_list")
    is_lime_list = (
        isinstance(raw_output, (list, tuple))
        and len(raw_output) > 0
        and (hasattr(raw_output[0], "as_map") or hasattr(raw_output[0], "as_list"))
    )
    if is_single_lime or is_lime_list:
        return from_lime(raw_output, feature_names=feature_names, target_class=target_class)

    # Handle legacy list-of-2D-arrays from SHAP multiclass shap_values: [class0_2d, class1_2d, ...]
    if (
        isinstance(raw_output, list)
        and len(raw_output) > 0
        and isinstance(raw_output[0], np.ndarray)
        and raw_output[0].ndim == 2
    ):
        arr = np.stack(raw_output, axis=-1).astype(np.float64)
    else:
        # Standard array-like output
        try:
            arr = np.asarray(raw_output, dtype=np.float64)
        except Exception as exc:
            raise ValidationError(
                f"Unsupported explainer output type '{type(raw_output).__name__}' could not be converted to attributions: {exc}"
            ) from exc

    if arr.ndim == 1:
        arr = arr.reshape(1, -1)
    elif arr.ndim == 3:
        # Multiclass 3D array: slice target_class
        if target_class is None:
            raise ValidationError(
                f"Explainer returned 3D multiclass attributions with shape {arr.shape}. "
                f"Explicit 'target_class' is required."
            )
        c = int(target_class)
        if c < 0 or c >= arr.shape[2]:
            raise ShapeMismatchError(
                f"target_class {c} is out of bounds for multiclass explainer output with {arr.shape[2]} classes."
            )
        arr = arr[:, :, c]
    elif arr.ndim != 2:
        raise ShapeMismatchError(
            f"Explainer attributions must be 1D, 2D, or 3D, got {arr.ndim}D with shape {arr.shape}."
        )

    if arr.shape[1] != len(feature_names):
        raise ShapeMismatchError(
            f"Explainer returned attributions with {arr.shape[1]} features, expected {len(feature_names)}."
        )

    return ExplanationBatch(arr, feature_names=feature_names, target_class=target_class)


def _compute_feature_space_distance(
    x_orig: np.ndarray,
    x_pert: np.ndarray,
    feat_stds: np.ndarray,
    cat_mask: np.ndarray,
) -> float:
    """
    Compute normalized feature space distance between original and perturbed instance.

    Uses normalized Euclidean distance for numerical features and discrete mismatch for categorical features.
    """
    dist_sq = 0.0
    for j in range(len(x_orig)):
        if cat_mask[j]:
            # Categorical feature: 1 if different, 0 if identical
            v_orig = x_orig[j]
            v_pert = x_pert[j]
            if (
                isinstance(v_orig, (int, float, np.number))
                and not isinstance(v_orig, (bool, np.bool_))
                and isinstance(v_pert, (int, float, np.number))
                and not isinstance(v_pert, (bool, np.bool_))
            ):
                if float(v_orig) != float(v_pert):
                    dist_sq += 1.0
            elif str(v_orig) != str(v_pert):
                dist_sq += 1.0
        else:
            # Numerical feature: normalized by feature standard deviation
            std_val = feat_stds[j] if feat_stds[j] > 1e-12 else 1.0
            val_diff = (float(x_pert[j]) - float(x_orig[j])) / std_val
            dist_sq += val_diff ** 2

    return float(math.sqrt(dist_sq))


def audit_stability(
    batch: ExplanationBatch,
    model: Any,
    explainer: Any,
    background_data: Any,
    perturbation_radius: float = 0.02,
    n_perturbations: int = 10,
    n_runs: int = 5,
    random_state: Optional[Union[int, np.random.RandomState]] = None,
    evaluation_data: Optional[Any] = None,
    target_class: Optional[int] = None,
    categorical_features: Optional[Sequence[Union[int, str]]] = None,
    metadata: Optional[Dict[str, Any]] = None,
    **kwargs: Any,
) -> AuditReport:
    """
    Audit explainer stability under bounded input perturbations and repeated evaluations.

    Evaluates two distinct stability dimensions:
    1. Empirical Local Lipschitz Sensitivity:
       Measures explanation sensitivity to small bounded changes in input instances:
       L(x, x') = ||g(x') - g(x)||_2 / ||x' - x||_2.
       Evaluates whether minor input perturbations cause disproportionate explanation shifts.
    2. Explainer Sampling Variance:
       Measures the variability of explanations across repeated runs of the same explainer
       on unchanged evaluation instances. Isolates internal Monte Carlo or surrogate sampling
       stochasticity from true input sensitivity.

    Parameters
    ----------
    batch : ExplanationBatch
        Immutable explanation batch containing baseline explanations.
    model : Any
        Trained model or prediction function (used if explainer requires it).
    explainer : Any
        Explainer callable `explainer(X)` or object producing explanation batches.
    background_data : Any
        Empirical training/reference dataset used to establish feature distributions,
        scales, limits, and valid categorical categories.
    perturbation_radius : float
        Standard deviation scale of Gaussian jitter relative to empirical feature standard deviations (default: 0.02).
    n_perturbations : int
        Number of perturbed neighbors generated per evaluation instance (default: 10).
    n_runs : int
        Number of repeated explainer runs on unchanged instances to measure sampling variance (default: 5).
    random_state : Optional[Union[int, np.random.RandomState]]
        Seed or RandomState instance for reproducible perturbation and sampling.
    evaluation_data : Optional[Any]
        The feature matrix/DataFrame corresponding to the instances explained in batch.
        If omitted, looks for 'data' or 'X' in batch.metadata or kwargs.
    target_class : Optional[int]
        Class index for multiclass models. Defaults to batch.target_class if not set.
    categorical_features : Optional[Sequence[Union[int, str]]]
        Explicit sequence of categorical feature indices or names. If None, auto-detected.
    metadata : Optional[Dict[str, Any]]
        Optional additional run metadata dictionary.
    **kwargs : Any
        Additional keyword arguments for backward compatibility (e.g., X, X_eval, data).

    Returns
    -------
    AuditReport
        Structured audit report containing empirical local Lipschitz sensitivity,
        explainer sampling variance, detailed per-instance metrics, and diagnostic findings.

    Raises
    ------
    ValidationError
        If inputs, parameters, or explainer callables are invalid.
    ShapeMismatchError
        If data shapes or feature counts do not match the ExplanationBatch.
    NumericalIntegrityError
        If evaluated attributions or numerical background data contain NaN or Inf.
    """
    # 1. Validate ExplanationBatch
    if not isinstance(batch, ExplanationBatch):
        raise ValidationError(
            f"batch must be an ExplanationBatch instance, got '{type(batch).__name__}'."
        )

    # 1b. Validate baseline batch evaluated entries for numerical integrity
    if batch.evaluated_mask is not None:
        baseline_eval_vals = batch.values[batch.evaluated_mask]
    else:
        baseline_eval_vals = batch.values
    if baseline_eval_vals.size > 0 and not np.all(np.isfinite(baseline_eval_vals)):
        raise NumericalIntegrityError(
            "Baseline ExplanationBatch contains non-finite values (NaN/Inf) in evaluated entries."
        )

    # 2. Validate configuration parameters
    if (
        isinstance(perturbation_radius, (bool, np.bool_))
        or not isinstance(perturbation_radius, (int, float, np.integer, np.floating))
    ):
        raise ValidationError(
            f"perturbation_radius must be a positive number > 0 and finite, got {perturbation_radius}."
        )
    perturbation_radius = float(perturbation_radius)
    if not math.isfinite(perturbation_radius) or perturbation_radius <= 0.0:
        raise ValidationError(
            f"perturbation_radius must be a positive number > 0 and finite, got {perturbation_radius}."
        )

    if not isinstance(n_perturbations, (int, np.integer)) or isinstance(n_perturbations, bool) or n_perturbations < 1:
        raise ValidationError(
            f"n_perturbations must be a positive integer >= 1, got {n_perturbations}."
        )
    n_perturbations = int(n_perturbations)

    if not isinstance(n_runs, (int, np.integer)) or isinstance(n_runs, bool) or n_runs < 1:
        raise ValidationError(
            f"n_runs must be a positive integer >= 1, got {n_runs}."
        )
    n_runs = int(n_runs)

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

    # 4. Resolve evaluation data
    eval_data_raw = evaluation_data
    if eval_data_raw is None:
        eval_data_raw = kwargs.get("X_eval", kwargs.get("X", kwargs.get("data")))
    if eval_data_raw is None:
        meta_dict = batch.metadata
        eval_data_raw = meta_dict.get("data", meta_dict.get("X", meta_dict.get("evaluation_data", meta_dict.get("instances"))))

    if eval_data_raw is None:
        raise ValidationError(
            "Evaluation feature data (X) must be provided via 'evaluation_data' or attached in batch.metadata['data']."
        )

    X_eval = _to_tabular_copy(eval_data_raw, name="evaluation_data")
    X_bg = _to_tabular_copy(background_data, name="background_data")

    n_instances = len(X_eval)
    n_bg_samples = len(X_bg)

    if n_instances != batch.n_instances:
        raise ShapeMismatchError(
            f"evaluation_data row count ({n_instances}) does not match ExplanationBatch instance count ({batch.n_instances})."
        )
    if n_bg_samples < 1:
        raise ValidationError("background_data must contain at least 1 instance, got 0.")

    X_eval = _align_tabular_features(X_eval, batch.feature_names, name="evaluation_data")
    X_bg = _align_tabular_features(X_bg, batch.feature_names, name="background_data")

    effective_target_class = target_class if target_class is not None else batch.target_class

    # 5. Initialize random state
    if isinstance(random_state, np.random.RandomState):
        rng = random_state
    elif random_state is not None:
        rng = np.random.RandomState(int(random_state))
    else:
        rng = np.random.RandomState()

    # 6. Feature statistics and categorical feature detection
    cat_mask = np.zeros(batch.n_features, dtype=bool)
    if categorical_features is not None:
        for cf in categorical_features:
            if isinstance(cf, (bool, np.bool_)):
                raise ValidationError(
                    f"categorical_features entries must be integer indices or string feature names, got bool ({cf})."
                )
            elif isinstance(cf, (int, np.integer)):
                idx = int(cf)
                if idx < 0 or idx >= batch.n_features:
                    raise ValidationError(
                        f"Categorical feature index {idx} is out of bounds for {batch.n_features} features."
                    )
                cat_mask[idx] = True
            elif isinstance(cf, str):
                if cf not in batch.feature_names:
                    raise ValidationError(
                        f"Categorical feature name '{cf}' not found in feature_names {batch.feature_names}."
                    )
                cat_mask[batch.feature_names.index(cf)] = True
            else:
                raise ValidationError(
                    f"categorical_features entries must be integer indices or string feature names, got '{type(cf).__name__}'."
                )
    else:
        # Auto-detect categorical columns: non-numeric or low-cardinality discrete
        for j in range(batch.n_features):
            if HAS_PANDAS and isinstance(X_bg, pd.DataFrame):
                col_s = X_bg.iloc[:, j]
                if not pd.api.types.is_numeric_dtype(col_s.dtype):
                    cat_mask[j] = True
                    continue
                if col_s.isna().any():
                    continue
                non_null = col_s.dropna()
                uniques = non_null.unique()
                is_float_col = pd.api.types.is_float_dtype(col_s.dtype)
                if (
                    len(uniques) > 0
                    and len(uniques) <= 4
                    and np.all(np.isfinite(uniques))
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
                        and np.all(np.isfinite(uniques))
                        and np.all(np.equal(np.mod(uniques, 1), 0))
                        and (not is_float_arr or len(uniques) < len(num_arr))
                    ):
                        cat_mask[j] = True
                except (ValueError, TypeError):
                    cat_mask[j] = True

    # Precompute statistics for numerical features and empirical category distributions for categorical
    feat_stds = np.zeros(batch.n_features, dtype=np.float64)
    feat_mins = np.zeros(batch.n_features, dtype=np.float64)
    feat_maxs = np.zeros(batch.n_features, dtype=np.float64)
    cat_distributions: Dict[int, Tuple[np.ndarray, np.ndarray]] = {}

    for j in range(batch.n_features):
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
                nan_c = int(np.isnan(col_num).sum())
                inf_c = int(np.isinf(col_num).sum())
                raise NumericalIntegrityError(
                    f"Numerical background column '{batch.feature_names[j]}' contains non-finite values ({nan_c} NaN, {inf_c} Inf)."
                )
            feat_stds[j] = float(np.std(col_num))
            feat_mins[j] = float(np.min(col_num))
            feat_maxs[j] = float(np.max(col_num))

    # Explainer invocation helper returning validated ExplanationBatch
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
            if effective_target_class is not None and lime_mode != "regression":
                try:
                    sig = inspect.signature(explainer.explain_instance)
                    accepts_labels = "labels" in sig.parameters or any(
                        p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()
                    )
                    if accepts_labels:
                        explain_kwargs["labels"] = (int(effective_target_class),)
                except (ValueError, TypeError):
                    pass

            lime_exps = [
                explainer.explain_instance(arr_in[row_idx], lime_predict_fn, **explain_kwargs)
                for row_idx in range(arr_in.shape[0])
            ]
            raw = from_lime(
                lime_exps,
                feature_names=batch.feature_names,
                target_class=effective_target_class,
            )
        else:
            raise ValidationError(f"Cannot invoke explainer of type {type(explainer).__name__}.")

        b = _coerce_to_batch(raw, feature_names=batch.feature_names, target_class=effective_target_class)

        # Validate numerical integrity ONLY on evaluated entries (masked-out entries may be NaN)
        if b.evaluated_mask is not None:
            eval_entries = b.values[b.evaluated_mask]
        else:
            eval_entries = b.values

        if eval_entries.size > 0 and not np.all(np.isfinite(eval_entries)):
            raise NumericalIntegrityError("Explainer returned attributions with non-finite values (NaN/Inf) in evaluated entries.")
        return b

    # Smoke test explainer on first instance
    first_row = _get_row(X_eval, 0)
    _ = _invoke_explainer(first_row)

    # -------------------------------------------------------------
    # PART A: EXPLAINER SAMPLING VARIANCE (ON UNCHANGED INPUTS)
    # -------------------------------------------------------------
    per_instance_sampling_var: List[Optional[float]] = []
    per_instance_feature_obs_counts: List[Dict[str, int]] = []
    per_instance_feature_sampling_var: List[Dict[str, Optional[float]]] = []

    if n_runs >= 2:
        for i in range(n_instances):
            x_row = _get_row(X_eval, i)
            run_batches: List[ExplanationBatch] = []
            for _ in range(n_runs):
                run_batches.append(_invoke_explainer(x_row))

            inst_obs_counts: Dict[str, int] = {}
            inst_feat_vars: Dict[str, Optional[float]] = {}
            valid_feat_vars: List[float] = []

            for j, feat_name in enumerate(batch.feature_names):
                obs_j: List[float] = []
                for b_r in run_batches:
                    is_eval = True if b_r.evaluated_mask is None else bool(b_r.evaluated_mask[0, j])
                    if is_eval:
                        obs_j.append(float(b_r.values[0, j]))

                obs_count = len(obs_j)
                inst_obs_counts[feat_name] = obs_count
                if obs_count >= 2:
                    var_j = float(np.var(np.asarray(obs_j, dtype=np.float64), ddof=1))
                    inst_feat_vars[feat_name] = var_j
                    valid_feat_vars.append(var_j)
                else:
                    inst_feat_vars[feat_name] = None

            per_instance_feature_obs_counts.append(inst_obs_counts)
            per_instance_feature_sampling_var.append(inst_feat_vars)

            if valid_feat_vars:
                per_instance_sampling_var.append(float(np.mean(valid_feat_vars)))
            else:
                per_instance_sampling_var.append(None)

        assessable_inst_vars = [v for v in per_instance_sampling_var if v is not None]
        if assessable_inst_vars:
            sampling_variance_mean: Optional[float] = float(np.mean(assessable_inst_vars))
            sampling_variance_max: Optional[float] = float(np.max(assessable_inst_vars))
            is_deterministic: Optional[bool] = bool(sampling_variance_mean < 1e-10)
        else:
            sampling_variance_mean = None
            sampling_variance_max = None
            is_deterministic = None
    else:
        sampling_variance_mean = None
        sampling_variance_max = None
        is_deterministic = None
        per_instance_sampling_var = [None] * n_instances
        per_instance_feature_obs_counts = [{fn: 0 for fn in batch.feature_names} for _ in range(n_instances)]
        per_instance_feature_sampling_var = [{fn: None for fn in batch.feature_names} for _ in range(n_instances)]

    # -------------------------------------------------------------
    # PART B: EMPIRICAL LOCAL LIPSCHITZ SENSITIVITY (PERTURBED INPUTS)
    # -------------------------------------------------------------
    per_instance_max_lip: List[Optional[float]] = []
    per_instance_mean_lip: List[Optional[float]] = []
    per_instance_lipschitz_observations: List[List[Optional[float]]] = []
    all_lipschitz_ratios: List[float] = []
    zero_distance_perturbations_count = 0
    zero_distance_zero_shift_count = 0
    zero_distance_nonzero_shift_count = 0
    unassessable_comparisons_count = 0

    for i in range(n_instances):
        x_row = _get_row(X_eval, i)
        x_orig_vals = _get_row_values(x_row)
        orig_attr = batch.values[i]
        orig_mask = (
            batch.evaluated_mask[i]
            if batch.evaluated_mask is not None
            else np.ones(batch.n_features, dtype=bool)
        )

        inst_ratios: List[float] = []
        inst_observations: List[Optional[float]] = []

        for _ in range(n_perturbations):
            # Generate perturbed copy of x_row preserving float precision for numerical features
            x_pert = _prepare_perturbation_row(x_row, cat_mask)

            for j in range(batch.n_features):
                if cat_mask[j]:
                    cats, probs = cat_distributions[j]
                    # Perturb category with probability scaled by perturbation_radius
                    if len(cats) > 1 and rng.rand() < min(1.0, perturbation_radius * 5.0):
                        chosen_cat = rng.choice(cats, p=probs)
                        if HAS_PANDAS and isinstance(x_pert, pd.DataFrame):
                            x_pert.iloc[0, j] = chosen_cat
                        else:
                            x_pert[0, j] = chosen_cat
                else:
                    std_j = feat_stds[j]
                    if std_j > 1e-12:
                        # Scaled Gaussian jitter bounded by empirical training limits
                        jitter = rng.normal(0.0, perturbation_radius * std_j)
                        val_orig = float(x_orig_vals[j])
                        new_val = float(np.clip(val_orig + jitter, feat_mins[j], feat_maxs[j]))
                        if HAS_PANDAS and isinstance(x_pert, pd.DataFrame):
                            x_pert.iloc[0, j] = new_val
                        else:
                            x_pert[0, j] = new_val
                    # Near-constant features (std_j <= 1e-12) remain unperturbed

            x_pert_vals = _get_row_values(x_pert)
            # Compute distance in input feature space
            d_x = _compute_feature_space_distance(x_orig_vals, x_pert_vals, feat_stds, cat_mask)

            # Generate explanation for perturbed instance
            b_pert = _invoke_explainer(x_pert)
            pert_attr = b_pert.values[0]
            pert_mask = (
                b_pert.evaluated_mask[0]
                if b_pert.evaluated_mask is not None
                else np.ones(batch.n_features, dtype=bool)
            )

            common_mask = orig_mask & pert_mask
            if not np.any(common_mask):
                # Insufficient common evaluated features -> comparison unassessable
                unassessable_comparisons_count += 1
                inst_observations.append(None)
                continue

            # Compute attribution change only across commonly evaluated features
            d_a = float(np.linalg.norm(pert_attr[common_mask] - orig_attr[common_mask]))

            if d_x > 1e-12:
                ratio = d_a / d_x
                inst_ratios.append(ratio)
                all_lipschitz_ratios.append(ratio)
                inst_observations.append(ratio)
            else:
                zero_distance_perturbations_count += 1
                if d_a <= 1e-12:
                    # 0/0 indeterminate: do not invent a zero sensitivity value
                    zero_distance_zero_shift_count += 1
                    inst_observations.append(None)
                else:
                    # Nonzero attribution shift under zero input shift -> non-finite sensitivity
                    zero_distance_nonzero_shift_count += 1
                    inst_ratios.append(math.inf)
                    all_lipschitz_ratios.append(math.inf)
                    inst_observations.append(math.inf)

        per_instance_lipschitz_observations.append(inst_observations)
        if inst_ratios:
            per_instance_max_lip.append(float(np.max(inst_ratios)))
            per_instance_mean_lip.append(float(np.mean(inst_ratios)))
        else:
            per_instance_max_lip.append(None)
            per_instance_mean_lip.append(None)

    aggregate_lipschitz_mean: Optional[float] = (
        float(np.mean(all_lipschitz_ratios)) if all_lipschitz_ratios else None
    )
    aggregate_lipschitz_max: Optional[float] = (
        float(np.max(all_lipschitz_ratios)) if all_lipschitz_ratios else None
    )

    metrics: Dict[str, Any] = {
        "empirical_local_lipschitz_mean": aggregate_lipschitz_mean,
        "empirical_local_lipschitz_max": aggregate_lipschitz_max,
        "sampling_variance_mean": sampling_variance_mean,
        "sampling_variance_max": sampling_variance_max,
        "is_deterministic_explainer": is_deterministic,
        "per_instance_lipschitz": per_instance_mean_lip,
        "per_instance_lipschitz_max": per_instance_max_lip,
        "per_instance_lipschitz_observations": per_instance_lipschitz_observations,
        "per_instance_sampling_variance": per_instance_sampling_var,
        "per_instance_feature_sampling_variance": per_instance_feature_sampling_var,
        "sampling_variance_observation_counts": per_instance_feature_obs_counts,
        "perturbation_radius": perturbation_radius,
        "n_perturbations": n_perturbations,
        "n_runs": n_runs,
        "n_instances": n_instances,
        "n_features": batch.n_features,
        "zero_distance_perturbations_count": zero_distance_perturbations_count,
        "zero_distance_zero_shift_count": zero_distance_zero_shift_count,
        "zero_distance_nonzero_shift_count": zero_distance_nonzero_shift_count,
        "unassessable_comparisons_count": unassessable_comparisons_count,
        "valid_lipschitz_observations_count": len(all_lipschitz_ratios),
        "target_class": effective_target_class,
    }

    # 7. Diagnostic findings
    findings: List[Finding] = []

    # Finding: Local Lipschitz Sensitivity
    if aggregate_lipschitz_mean is None:
        findings.append(
            Finding(
                dimension="stability",
                severity=Severity.INFO,
                title="Empirical Local Lipschitz Sensitivity Unavailable",
                description=(
                    "Local Lipschitz sensitivity could not be assessed because no perturbation yielded both "
                    "commonly evaluated features and a well-defined sensitivity ratio."
                ),
                metric_name="empirical_local_lipschitz_mean",
                metric_value=None,
                details={
                    "unassessable_comparisons_count": unassessable_comparisons_count,
                    "zero_distance_zero_shift_count": zero_distance_zero_shift_count,
                    "radius": perturbation_radius,
                    "n_perturbations": n_perturbations,
                },
            )
        )
    elif math.isinf(aggregate_lipschitz_mean):
        findings.append(
            Finding(
                dimension="stability",
                severity=Severity.HIGH,
                title="Non-Finite Local Lipschitz Sensitivity Detected",
                description=(
                    f"Detected {zero_distance_nonzero_shift_count} perturbation(s) where input distance was zero "
                    f"but attribution shift was nonzero, yielding non-finite (infinite) local sensitivity."
                ),
                metric_name="zero_distance_nonzero_shift_count",
                metric_value=float(zero_distance_nonzero_shift_count),
                details={
                    "mean_lipschitz": aggregate_lipschitz_mean,
                    "max_lipschitz": aggregate_lipschitz_max,
                    "zero_distance_nonzero_shift_count": zero_distance_nonzero_shift_count,
                },
            )
        )
    else:
        findings.append(
            Finding(
                dimension="stability",
                severity=Severity.INFO if aggregate_lipschitz_mean <= 1.0 else Severity.MEDIUM,
                title="Empirical Local Lipschitz Sensitivity Evaluated",
                description=(
                    f"Mean empirical local Lipschitz sensitivity is {aggregate_lipschitz_mean:.4f} "
                    f"(max: {aggregate_lipschitz_max:.4f}) under {perturbation_radius:.2f} standard deviation input perturbations. "
                    f"Measures the ratio of attribution shifts to input perturbation distances."
                ),
                metric_name="empirical_local_lipschitz_mean",
                metric_value=aggregate_lipschitz_mean,
                details={
                    "mean_lipschitz": aggregate_lipschitz_mean,
                    "max_lipschitz": aggregate_lipschitz_max,
                    "radius": perturbation_radius,
                    "n_perturbations": n_perturbations,
                },
            )
        )

    # Finding: Explainer Sampling Variance
    if sampling_variance_mean is None:
        reason = (
            "only 1 repeated run was requested (n_runs=1)"
            if n_runs < 2
            else "fewer than 2 valid evaluated observations were available per feature across repeated runs"
        )
        findings.append(
            Finding(
                dimension="stability",
                severity=Severity.INFO,
                title="Explainer Sampling Variance Unavailable",
                description=(
                    f"Explainer sampling variance could not be measured because {reason}. "
                    f"Determinism classification is unavailable."
                ),
                metric_name="sampling_variance_mean",
                metric_value=None,
                details={
                    "n_runs": n_runs,
                    "is_deterministic": None,
                },
            )
        )
    else:
        findings.append(
            Finding(
                dimension="stability",
                severity=Severity.INFO if is_deterministic else Severity.MEDIUM,
                title="Explainer Sampling Variance Evaluated",
                description=(
                    f"Mean explainer sampling variance across {n_runs} repeated runs on unchanged inputs is "
                    f"{sampling_variance_mean:.6f}. Explainer is classified as "
                    f"{'deterministic' if is_deterministic else 'stochastic'}."
                ),
                metric_name="sampling_variance_mean",
                metric_value=sampling_variance_mean,
                details={
                    "sampling_variance_mean": sampling_variance_mean,
                    "sampling_variance_max": sampling_variance_max,
                    "n_runs": n_runs,
                    "is_deterministic": is_deterministic,
                },
            )
        )

    if zero_distance_perturbations_count > 0:
        findings.append(
            Finding(
                dimension="stability",
                severity=Severity.MEDIUM if zero_distance_nonzero_shift_count > 0 else Severity.INFO,
                title="Zero-Distance Perturbations Encountered",
                description=(
                    f"{zero_distance_perturbations_count} perturbed instance(s) had effectively zero distance "
                    f"from the original input ({zero_distance_zero_shift_count} with zero attribution shift, "
                    f"{zero_distance_nonzero_shift_count} with nonzero attribution shift)."
                ),
                metric_name="zero_distance_perturbations_count",
                metric_value=float(zero_distance_perturbations_count),
                details={
                    "zero_distance_zero_shift_count": zero_distance_zero_shift_count,
                    "zero_distance_nonzero_shift_count": zero_distance_nonzero_shift_count,
                },
            )
        )

    if unassessable_comparisons_count > 0:
        findings.append(
            Finding(
                dimension="stability",
                severity=Severity.INFO,
                title="Unassessable Sparse Attribution Comparisons",
                description=(
                    f"{unassessable_comparisons_count} perturbation comparison(s) had zero commonly evaluated features "
                    f"between original and perturbed explanations and were excluded from sensitivity aggregation."
                ),
                metric_name="unassessable_comparisons_count",
                metric_value=float(unassessable_comparisons_count),
            )
        )

    canonical_meta: Dict[str, Any] = {
        "perturbation_radius": perturbation_radius,
        "n_perturbations": n_perturbations,
        "n_runs": n_runs,
        "target_class": effective_target_class,
        "random_state": int(random_state) if isinstance(random_state, (int, np.integer)) else None,
    }
    report_meta: Dict[str, Any] = dict(metadata) if metadata else {}
    report_meta.update(canonical_meta)

    is_assessed = (aggregate_lipschitz_mean is not None) or (sampling_variance_mean is not None)

    return AuditReport(
        dimension="stability",
        metrics=metrics,
        findings=findings,
        is_assessed=is_assessed,
        score=None,  # Scoring is deferred/unapproved for stability
        metadata=report_meta,
    )
