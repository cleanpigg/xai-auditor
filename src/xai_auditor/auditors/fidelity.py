"""
Fidelity Auditor for xai-auditor v1.0.0.

Evaluates post-hoc explanation fidelity through empirical feature perturbation,
measuring Area Over the Perturbation Curve (AOPC) for feature deletion and insertion,
and the Soft Monotonicity Violation Rate accounting for signed attributions.
"""

from typing import Any, Callable, Dict, List, Optional, Tuple, Union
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
from xai_auditor.results.models import AuditReport, Finding, Severity


def _resolve_predict_fn(model: Any) -> Callable[[Any], Any]:
    """
    Resolve a callable prediction function from model object.

    Supports direct callables, sklearn-like estimators with predict_proba, or predict.
    """
    if callable(model):
        return model
    if hasattr(model, "predict_proba") and callable(getattr(model, "predict_proba")):
        return getattr(model, "predict_proba")
    if hasattr(model, "predict") and callable(getattr(model, "predict")):
        return getattr(model, "predict")
    raise ValidationError(
        f"model must be a callable or expose predict_proba/predict methods, got '{type(model).__name__}'."
    )


def _extract_target_predictions(
    raw_preds: Any,
    target_class: Optional[int],
    n_expected: int,
) -> Tuple[np.ndarray, Optional[int]]:
    """
    Extract 1D continuous target prediction vector and resolved target class.

    Parameters
    ----------
    raw_preds : Any
        Model prediction output.
    target_class : Optional[int]
        Target class index if specified.
    n_expected : int
        Expected number of predictions matching sample count.

    Returns
    -------
    Tuple[np.ndarray, Optional[int]]
        1D float64 continuous predictions and resolved target class index.
    """
    try:
        preds_arr = np.asarray(raw_preds)
    except Exception as exc:
        raise ValidationError(f"Model predictions could not be converted to numpy array: {exc}") from exc

    if preds_arr.shape[0] != n_expected:
        raise ShapeMismatchError(
            f"Model returned {preds_arr.shape[0]} predictions, expected {n_expected} matching evaluation batch."
        )

    # Check for NaN / Inf in predictions
    if not np.all(np.isfinite(preds_arr)):
        nan_c = int(np.isnan(preds_arr).sum())
        inf_c = int(np.isinf(preds_arr).sum())
        raise NumericalIntegrityError(
            f"Model predictions contain non-finite values ({nan_c} NaN, {inf_c} Inf)."
        )

    # Check for discrete integer class labels
    if np.issubdtype(preds_arr.dtype, np.integer) and preds_arr.ndim <= 2:
        raise ValidationError(
            "Fidelity audit requires continuous predictions, probabilities (e.g., model.predict_proba), "
            "or continuous decision scores, not discrete integer class labels."
        )

    preds_arr = preds_arr.astype(np.float64)

    if preds_arr.ndim == 1:
        # 1D regression output or decision score
        return preds_arr, None

    elif preds_arr.ndim == 2:
        n_rows, n_cols = preds_arr.shape
        if n_cols == 1:
            return preds_arr[:, 0], None
        elif n_cols == 2:
            # Binary classification: default to class 1 (positive class) if not specified
            c = 1 if target_class is None else int(target_class)
            if c < 0 or c >= 2:
                raise ShapeMismatchError(
                    f"target_class {c} is out of bounds for binary model with 2 classes (valid: [0, 1])."
                )
            return preds_arr[:, c], c
        else:
            # Multiclass: explicit target_class is required
            if target_class is None:
                raise ValidationError(
                    f"Multiclass model output detected with shape ({n_rows}, {n_cols}) classes. "
                    f"You must explicitly specify 'target_class' (or set it on ExplanationBatch). "
                    f"Implicitly defaulting to class index 0 is disallowed to prevent silent evaluation errors."
                )
            c = int(target_class)
            if c < 0 or c >= n_cols:
                raise ShapeMismatchError(
                    f"target_class {c} is out of bounds for multiclass model with {n_cols} classes (valid: [0, {n_cols - 1}])."
                )
            return preds_arr[:, c], c
    else:
        raise ShapeMismatchError(
            f"Model prediction output must be 1D or 2D, got {preds_arr.ndim}D with shape {preds_arr.shape}."
        )


def _to_tabular_container(data: Any, name: str) -> Any:
    """Validate and return safe copy of tabular container (DataFrame or ndarray)."""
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
            f"{name} must be a 2-dimensional tabular dataset, got {arr.ndim}D with shape {arr.shape}."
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
    """Extract a single row from container preserving structure."""
    if HAS_PANDAS and isinstance(container, pd.DataFrame):
        return container.iloc[[idx]].copy()
    return container[idx : idx + 1].copy()


def _get_column_names(container: Any, n_features: int) -> Tuple[str, ...]:
    """Get column identifiers for indexing."""
    if HAS_PANDAS and isinstance(container, pd.DataFrame):
        return tuple(str(c) for c in container.columns)
    return tuple(str(i) for i in range(n_features))


def _replace_feature_in_batch(
    target_container: Any,
    source_container: Any,
    feat_idx: int,
    col_name: Optional[str] = None,
) -> None:
    """Replace a feature in target_container with values from source_container in-place."""
    if HAS_PANDAS and isinstance(target_container, pd.DataFrame):
        col_key = col_name if (col_name is not None and col_name in target_container.columns) else target_container.columns[feat_idx]
        src_col = col_name if (col_name is not None and HAS_PANDAS and isinstance(source_container, pd.DataFrame) and col_name in source_container.columns) else (source_container.columns[feat_idx] if HAS_PANDAS and isinstance(source_container, pd.DataFrame) else None)
        if src_col is not None:
            target_container[col_key] = source_container[src_col].values
        else:
            target_container[col_key] = np.asarray(source_container)[:, feat_idx]
    else:
        if HAS_PANDAS and isinstance(source_container, pd.DataFrame):
            target_container[:, feat_idx] = source_container.iloc[:, feat_idx].values
        else:
            target_container[:, feat_idx] = np.asarray(source_container)[:, feat_idx]


def _set_feature_constant_in_batch(
    target_container: Any,
    feat_idx: int,
    value: Any,
    col_name: Optional[str] = None,
) -> None:
    """Set a feature in target_container to a constant value across all rows."""
    if HAS_PANDAS and isinstance(target_container, pd.DataFrame):
        col_key = col_name if (col_name is not None and col_name in target_container.columns) else target_container.columns[feat_idx]
        target_container[col_key] = value
    else:
        target_container[:, feat_idx] = value


def _promote_array_for_mixed_replacement(
    batch_arr: np.ndarray,
    other_container: Any,
) -> np.ndarray:
    """
    Promote a numeric/boolean NumPy perturbation batch to the common NumPy result dtype
    of `batch_arr` and `other_container` so inserting floating-point replacement values
    into an integer batch does not silently truncate decimals.
    """
    if not (np.issubdtype(batch_arr.dtype, np.number) or np.issubdtype(batch_arr.dtype, np.bool_)):
        return batch_arr

    other_dtypes: List[np.dtype] = []
    if HAS_PANDAS and isinstance(other_container, pd.DataFrame):
        for dt in other_container.dtypes:
            if pd.api.types.is_numeric_dtype(dt) or pd.api.types.is_bool_dtype(dt):
                other_dtypes.append(np.dtype(dt))
    else:
        other_arr = np.asarray(other_container)
        if np.issubdtype(other_arr.dtype, np.number) or np.issubdtype(other_arr.dtype, np.bool_):
            other_dtypes.append(other_arr.dtype)

    if not other_dtypes:
        return batch_arr

    common_dtype = np.result_type(batch_arr.dtype, *other_dtypes)
    if common_dtype != batch_arr.dtype:
        return batch_arr.astype(common_dtype)
    return batch_arr


def audit_fidelity(
    batch: ExplanationBatch,
    model: Any,
    background_data: Any,
    k_steps: int = 10,
    samples_per_step: int = 20,
    target_class: Optional[int] = None,
    evaluation_data: Optional[Any] = None,
    random_state: Optional[Union[int, np.random.RandomState]] = 42,
    metadata: Optional[Dict[str, Any]] = None,
    **kwargs: Any,
) -> AuditReport:
    """
    Audit explanation fidelity through empirical feature deletion, insertion, and signed monotonicity.

    Fidelity measures how truthfully post-hoc feature attributions reflect the underlying
    model's prediction mechanics:
    - AOPC Deletion: Area Over the Perturbation Curve when removing top-attributed features
      (replacing them with empirical background marginals). A higher deletion drop indicates
      the explainer identified genuinely impactful model features.
    - AOPC Insertion: Area Over the Perturbation Curve when restoring top-attributed features
      into an empirical background baseline. A higher insertion recovery indicates that restoring
      the top features rapidly recovers model predictions.
    - Soft Monotonicity Violation Rate: The frequency with which feature removal contradicts
      the signed attribution direction:
        * Removing a positive contributor (v > 0) is expected not to increase the target prediction.
        * Removing a negative suppressor (v < 0) is expected not to decrease the target prediction.
        * Zero-attribution features (v = 0) have no directional expectation and do not trigger violations.

    Parameters
    ----------
    batch : ExplanationBatch
        Immutable explanation batch containing attribution values (n_instances, n_features).
    model : Any
        Trained model or prediction callable returning continuous scores or probabilities.
    background_data : Any
        Empirical reference dataset (ndarray, DataFrame, or sequence) used for feature replacement.
    k_steps : int
        Maximum number of feature perturbation steps (default: 10).
    samples_per_step : int
        Number of empirical background samples to marginalize over at each step (default: 20).
    target_class : Optional[int]
        Class index to evaluate for multiclass models. Mandatory for multiclass models (>2 classes)
        if not already configured on the ExplanationBatch.
    evaluation_data : Optional[Any]
        The feature matrix/DataFrame corresponding to the instances explained in batch.
        If omitted, looks for 'data' or 'X' in batch.metadata or kwargs.
    random_state : Optional[Union[int, np.random.RandomState]]
        Seed or RandomState instance for reproducible empirical background sampling (default: 42).
    metadata : Optional[Dict[str, Any]]
        Optional additional run metadata dictionary.
    **kwargs : Any
        Additional keyword arguments for backward compatibility (e.g., X, X_eval, data).

    Returns
    -------
    AuditReport
        Structured audit report containing AOPC Deletion, AOPC Insertion, Soft Monotonicity
        Violation Rate, detailed prediction curves, and diagnostic findings.

    Raises
    ------
    ValidationError
        If input types, step configurations, or data dimensions are invalid.
    ShapeMismatchError
        If background data or evaluation data shapes do not match the ExplanationBatch.
    NumericalIntegrityError
        If evaluated attribution entries or model predictions contain NaN or Inf.
    """
    # 1. Validate ExplanationBatch
    if not isinstance(batch, ExplanationBatch):
        raise ValidationError(
            f"batch must be an ExplanationBatch instance, got '{type(batch).__name__}'."
        )

    # 1b. Validate evaluated attribution entries for numerical integrity
    if batch.evaluated_mask is not None:
        evaluated_vals = batch.values[batch.evaluated_mask]
    else:
        evaluated_vals = batch.values
    if evaluated_vals.size > 0 and not np.all(np.isfinite(evaluated_vals)):
        nan_c = int(np.isnan(evaluated_vals).sum())
        inf_c = int(np.isinf(evaluated_vals).sum())
        raise NumericalIntegrityError(
            f"ExplanationBatch contains non-finite attribution values in evaluated entries ({nan_c} NaN, {inf_c} Inf)."
        )

    # 2. Validate perturbation parameters (explicitly reject booleans)
    if isinstance(k_steps, (bool, np.bool_)) or not isinstance(k_steps, (int, np.integer)) or k_steps < 1:
        raise ValidationError(f"k_steps must be a positive integer >= 1, got {k_steps}.")
    k_steps = int(k_steps)

    if (
        isinstance(samples_per_step, (bool, np.bool_))
        or not isinstance(samples_per_step, (int, np.integer))
        or samples_per_step < 1
    ):
        raise ValidationError(f"samples_per_step must be a positive integer >= 1, got {samples_per_step}.")
    samples_per_step = int(samples_per_step)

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

    # 3. Resolve evaluation data
    eval_data_raw = evaluation_data
    if eval_data_raw is None:
        eval_data_raw = kwargs.get("X_eval", kwargs.get("X", kwargs.get("data")))
    if eval_data_raw is None:
        meta_dict = batch.metadata
        eval_data_raw = meta_dict.get("data", meta_dict.get("X", meta_dict.get("evaluation_data", meta_dict.get("instances"))))

    if eval_data_raw is None:
        raise ValidationError(
            "Evaluation feature data (X) must be provided via the 'evaluation_data' argument "
            "or attached in batch.metadata under 'data' or 'X'."
        )

    # 4. Containers, shape checks, and DataFrame column alignment
    X_eval = _to_tabular_container(eval_data_raw, name="evaluation_data")
    X_bg = _to_tabular_container(background_data, name="background_data")

    n_instances = len(X_eval)
    n_bg_samples = len(X_bg)

    if n_instances != batch.n_instances:
        raise ShapeMismatchError(
            f"evaluation_data row count ({n_instances}) does not match ExplanationBatch instance count ({batch.n_instances})."
        )

    if n_bg_samples < 1:
        raise ValidationError("background_data must contain at least 1 background instance, got 0.")

    X_eval = _align_tabular_features(X_eval, batch.feature_names, name="evaluation_data")
    X_bg = _align_tabular_features(X_bg, batch.feature_names, name="background_data")

    # 5. Resolve callable predict function and smoke-test output
    predict_fn = _resolve_predict_fn(model)

    # Resolve target_class preference: explicit argument takes precedence over batch.target_class
    effective_target_class = target_class if target_class is not None else batch.target_class

    # Test prediction on initial sample to validate output shape and multiclass requirement
    test_slice = _get_row(X_eval, 0)
    test_pred_raw = predict_fn(test_slice)
    _, resolved_target_class = _extract_target_predictions(test_pred_raw, effective_target_class, n_expected=1)

    # 6. Initialize random state
    if isinstance(random_state, np.random.RandomState):
        rng = random_state
    elif random_state is not None:
        rng = np.random.RandomState(int(random_state))
    else:
        rng = np.random.RandomState()

    sample_size = min(samples_per_step, n_bg_samples)

    # 7. Instance-level perturbation and evaluation loops
    instance_deletion_aopc: List[float] = []
    instance_insertion_aopc: List[float] = []
    instance_deletion_curves: List[List[float]] = []
    instance_insertion_curves: List[List[float]] = []
    zero_evaluated_instances: List[int] = []

    total_directional_checks = 0
    total_monotonicity_violations = 0
    zero_attribution_steps_count = 0

    col_names = _get_column_names(X_eval, batch.n_features)

    for i in range(n_instances):
        attr_vals = batch.values[i]
        mask = batch.evaluated_mask[i] if batch.evaluated_mask is not None else np.ones(batch.n_features, dtype=bool)

        # Restrict ranking to evaluated features only; sort descending by |v_j|,
        # breaking ties deterministically ascending by canonical feature name.
        evaluated_indices = [j for j in range(batch.n_features) if bool(mask[j])]
        evaluated_indices.sort(key=lambda j: (-float(abs(attr_vals[j])), batch.feature_names[j]))

        inst_steps = min(k_steps, len(evaluated_indices))
        if inst_steps == 0:
            zero_evaluated_instances.append(i)
            continue

        x_row = _get_row(X_eval, i)

        # Baseline original prediction f(x)
        orig_pred_arr, _ = _extract_target_predictions(predict_fn(x_row), resolved_target_class, n_expected=1)
        orig_pred = float(orig_pred_arr[0])

        # Draw empirical background sample for instance i
        if n_bg_samples >= sample_size:
            bg_indices = rng.choice(n_bg_samples, size=sample_size, replace=False)
        else:
            bg_indices = rng.choice(n_bg_samples, size=sample_size, replace=True)

        if HAS_PANDAS and isinstance(X_bg, pd.DataFrame):
            bg_sample = X_bg.iloc[bg_indices].copy()
        else:
            bg_sample = X_bg[bg_indices].copy()

        # -----------------------------
        # A. DELETION PERTURBATION
        # -----------------------------
        # Start with S copies of instance x
        if HAS_PANDAS and isinstance(X_eval, pd.DataFrame):
            del_batch = pd.concat([x_row] * sample_size, ignore_index=True)
        else:
            del_batch = np.repeat(np.asarray(x_row), sample_size, axis=0)
            del_batch = _promote_array_for_mixed_replacement(del_batch, bg_sample)

        del_curve = [orig_pred]
        prev_pred = orig_pred

        for s in range(inst_steps):
            feat_idx = evaluated_indices[s]
            col_id = col_names[feat_idx] if feat_idx < len(col_names) else None
            attr_val = float(attr_vals[feat_idx])

            # Replace feature with empirical background values
            _replace_feature_in_batch(del_batch, bg_sample, feat_idx, col_name=col_id)

            # Evaluate model
            step_preds_raw = predict_fn(del_batch)
            step_preds, _ = _extract_target_predictions(step_preds_raw, resolved_target_class, n_expected=sample_size)
            step_mean = float(np.mean(step_preds))
            del_curve.append(step_mean)

            # Check signed directional monotonicity:
            # Change from previous step caused by removing feat_idx
            delta = step_mean - prev_pred
            tol = 1e-5

            if attr_val > 1e-7:
                # Positive contributor: removing it is expected not to increase prediction (delta <= tol)
                total_directional_checks += 1
                if delta > tol:
                    total_monotonicity_violations += 1
            elif attr_val < -1e-7:
                # Negative suppressor: removing it is expected not to decrease prediction (delta >= -tol)
                total_directional_checks += 1
                if delta < -tol:
                    total_monotonicity_violations += 1
            else:
                # Zero attribution: no directional expectation
                zero_attribution_steps_count += 1

            prev_pred = step_mean

        instance_deletion_curves.append(del_curve)
        # Deletion AOPC = mean drop from original prediction across perturbation steps
        del_drops = [orig_pred - pt for pt in del_curve[1:]]
        instance_deletion_aopc.append(float(np.mean(del_drops)))

        # -----------------------------
        # B. INSERTION PERTURBATION
        # -----------------------------
        # Start with empirical background baseline
        ins_batch = bg_sample.copy()
        if not (HAS_PANDAS and isinstance(ins_batch, pd.DataFrame)):
            ins_batch = _promote_array_for_mixed_replacement(ins_batch, x_row)

        # Step 0 prediction: mean prediction on background sample
        bg_preds_raw = predict_fn(ins_batch)
        bg_preds, _ = _extract_target_predictions(bg_preds_raw, resolved_target_class, n_expected=sample_size)
        bg_baseline = float(np.mean(bg_preds))

        ins_curve = [bg_baseline]

        for s in range(inst_steps):
            feat_idx = evaluated_indices[s]
            col_id = col_names[feat_idx] if feat_idx < len(col_names) else None
            # Get original feature value from x_row
            if HAS_PANDAS and isinstance(x_row, pd.DataFrame):
                feat_val = x_row.iloc[0, feat_idx]
            else:
                feat_val = np.asarray(x_row)[0, feat_idx]

            # Insert original feature value into ins_batch across all rows
            _set_feature_constant_in_batch(ins_batch, feat_idx, feat_val, col_name=col_id)

            # Evaluate model
            step_preds_raw = predict_fn(ins_batch)
            step_preds, _ = _extract_target_predictions(step_preds_raw, resolved_target_class, n_expected=sample_size)
            step_mean = float(np.mean(step_preds))
            ins_curve.append(step_mean)

        instance_insertion_curves.append(ins_curve)
        # Insertion AOPC = mean recovery from background baseline across perturbation steps
        ins_recoveries = [pt - bg_baseline for pt in ins_curve[1:]]
        instance_insertion_aopc.append(float(np.mean(ins_recoveries)))

    # 8. Compute global metrics
    n_assessed_instances = len(instance_deletion_aopc)
    is_assessed = n_assessed_instances > 0
    max_executed_steps = max((len(c) - 1 for c in instance_deletion_curves), default=0)

    if is_assessed:
        mean_del_aopc: Optional[float] = float(np.mean(instance_deletion_aopc))
        mean_ins_aopc: Optional[float] = float(np.mean(instance_insertion_aopc))
        soft_monotonicity_violation_rate: Optional[float] = (
            float(total_monotonicity_violations / total_directional_checks)
            if total_directional_checks > 0
            else 0.0
        )
        avg_deletion_curve = [
            float(np.mean([c[s] for c in instance_deletion_curves if s < len(c)]))
            for s in range(max_executed_steps + 1)
        ]
        avg_insertion_curve = [
            float(np.mean([c[s] for c in instance_insertion_curves if s < len(c)]))
            for s in range(max_executed_steps + 1)
        ]
    else:
        mean_del_aopc = None
        mean_ins_aopc = None
        soft_monotonicity_violation_rate = None
        avg_deletion_curve = []
        avg_insertion_curve = []

    metrics: Dict[str, Any] = {
        "aopc_deletion": mean_del_aopc,
        "aopc_insertion": mean_ins_aopc,
        "soft_monotonicity_violation_rate": soft_monotonicity_violation_rate,
        "total_directional_checks": total_directional_checks,
        "monotonicity_violations_count": total_monotonicity_violations,
        "zero_attribution_steps_count": zero_attribution_steps_count,
        "deletion_curve": avg_deletion_curve,
        "insertion_curve": avg_insertion_curve,
        "k_steps": max_executed_steps,
        "requested_k_steps": k_steps,
        "samples_per_step": sample_size,
        "requested_samples_per_step": samples_per_step,
        "target_class": resolved_target_class,
        "n_instances": n_instances,
        "assessable_instance_count": n_assessed_instances,
        "empty_evaluation_instances_count": len(zero_evaluated_instances),
        "n_features": batch.n_features,
        "background_sample_count": n_bg_samples,
    }

    # 9. Diagnostic findings
    findings: List[Finding] = []

    if is_assessed and mean_del_aopc is not None and mean_ins_aopc is not None and soft_monotonicity_violation_rate is not None:
        # Finding: AOPC Deletion
        findings.append(
            Finding(
                dimension="fidelity",
                severity=Severity.INFO,
                title="AOPC Deletion Evaluated",
                description=(
                    f"Area Over the Perturbation Curve (AOPC) for deletion is {mean_del_aopc:.4f} across up to {max_executed_steps} steps. "
                    f"Measures mean prediction change when top-importance evaluated features are progressively ablated with empirical background marginals."
                ),
                metric_name="aopc_deletion",
                metric_value=mean_del_aopc,
                details={"aopc_deletion": mean_del_aopc, "k_steps": max_executed_steps},
            )
        )

        # Finding: AOPC Insertion
        findings.append(
            Finding(
                dimension="fidelity",
                severity=Severity.INFO,
                title="AOPC Insertion Evaluated",
                description=(
                    f"Area Over the Perturbation Curve (AOPC) for insertion is {mean_ins_aopc:.4f} across up to {max_executed_steps} steps. "
                    f"Measures prediction recovery as top-importance evaluated features are progressively restored into an empirical background baseline."
                ),
                metric_name="aopc_insertion",
                metric_value=mean_ins_aopc,
                details={"aopc_insertion": mean_ins_aopc, "k_steps": max_executed_steps},
            )
        )

        # Finding: Soft Monotonicity
        findings.append(
            Finding(
                dimension="fidelity",
                severity=Severity.INFO if soft_monotonicity_violation_rate <= 0.15 else Severity.MEDIUM,
                title="Soft Monotonicity Violation Rate Evaluated",
                description=(
                    f"Soft Monotonicity Violation Rate is {soft_monotonicity_violation_rate:.2%} "
                    f"({total_monotonicity_violations} violations across {total_directional_checks} directional checks). "
                    f"Evaluates whether removing positive contributors does not increase target prediction and removing negative suppressors does not decrease target prediction."
                ),
                metric_name="soft_monotonicity_violation_rate",
                metric_value=soft_monotonicity_violation_rate,
                details={
                    "violation_rate": soft_monotonicity_violation_rate,
                    "violations": total_monotonicity_violations,
                    "checks": total_directional_checks,
                    "zero_steps": zero_attribution_steps_count,
                },
            )
        )

        if zero_evaluated_instances:
            findings.append(
                Finding(
                    dimension="fidelity",
                    severity=Severity.INFO,
                    title="Instances With Zero Evaluated Features Excluded",
                    description=(
                        f"{len(zero_evaluated_instances)} instance(s) had zero evaluated features (evaluated_mask is False for all features) "
                        f"and were excluded from fidelity aggregation."
                    ),
                    metric_name="empty_evaluation_instances_count",
                    metric_value=float(len(zero_evaluated_instances)),
                    details={"empty_instance_indices": zero_evaluated_instances},
                )
            )
    else:
        findings.append(
            Finding(
                dimension="fidelity",
                severity=Severity.INFO,
                title="Fidelity Unassessed: No Evaluated Features",
                description=(
                    f"All {n_instances} instance(s) had zero evaluated features (evaluated_mask is False for all features). "
                    f"Fidelity perturbation metrics (aopc_deletion, aopc_insertion, soft_monotonicity_violation_rate) could not be assessed."
                ),
                metric_name="assessable_instance_count",
                metric_value=0.0,
                details={
                    "empty_instance_indices": zero_evaluated_instances,
                    "n_instances": n_instances,
                },
            )
        )

    # Finding: Multiclass / Target Class info
    if resolved_target_class is not None:
        findings.append(
            Finding(
                dimension="fidelity",
                severity=Severity.INFO,
                title="Target Class Specified",
                description=f"Fidelity metrics evaluated specifically against target class index {resolved_target_class}.",
                metric_name="target_class",
                metric_value=float(resolved_target_class),
                details={"target_class": resolved_target_class},
            )
        )

    canonical_meta: Dict[str, Any] = {
        "k_steps": max_executed_steps,
        "samples_per_step": sample_size,
        "target_class": resolved_target_class,
        "random_state": int(random_state) if isinstance(random_state, (int, np.integer)) else None,
    }
    report_meta: Dict[str, Any] = dict(metadata) if metadata else {}
    report_meta.update(canonical_meta)

    return AuditReport(
        dimension="fidelity",
        metrics=metrics,
        findings=findings,
        is_assessed=is_assessed,
        score=None,  # Scoring is deferred/unapproved for fidelity
        metadata=report_meta,
    )
