"""
Unified Auditor Orchestrator for xai-auditor v1.0.0.

Coordinates execution across any selected combination of the six individual
audit functions (`coverage`, `consistency`, `fidelity`, `stability`,
`manipulation`, `drift`) without duplicating audit logic or imposing an
artificial composite score.
"""

from collections.abc import Mapping, Sequence
import inspect
from typing import Any, Callable, Dict, FrozenSet, List, Optional, Tuple, Union
import numpy as np

from xai_auditor.auditors.consistency import audit_consistency
from xai_auditor.auditors.coverage import audit_coverage
from xai_auditor.auditors.drift import audit_drift
from xai_auditor.auditors.fidelity import audit_fidelity
from xai_auditor.auditors.manipulation import audit_manipulation
from xai_auditor.auditors.stability import audit_stability
from xai_auditor.core.batch import ExplanationBatch
from xai_auditor.core.exceptions import (
    AuditExecutionError,
    ValidationError,
    XAIAuditorError,
)
from xai_auditor.results.models import AuditFailure, AuditReport, AuditRunResult

_AVAILABLE_AUDITS: Tuple[str, ...] = (
    "coverage",
    "consistency",
    "fidelity",
    "stability",
    "manipulation",
    "drift",
)

# Documented parameter aliases normalized to canonical audit keyword names before invocation.
_DIMENSION_ALIAS_TO_CANONICAL: Dict[str, Dict[str, str]] = {
    "coverage": {},
    "consistency": {},
    "fidelity": {
        "X": "evaluation_data",
        "X_eval": "evaluation_data",
        "data": "evaluation_data",
    },
    "stability": {
        "X": "evaluation_data",
        "X_eval": "evaluation_data",
        "data": "evaluation_data",
    },
    "manipulation": {
        "X": "evaluation_data",
        "X_eval": "evaluation_data",
        "data": "evaluation_data",
        "y_bg": "y",
        "y_train": "y",
        "y_background": "y",
        "targets": "y",
    },
    "drift": {},
}

# Authoritative AuditRunResult metadata keys that user-supplied metadata cannot overwrite.
_RESERVED_RUN_METADATA_KEYS: FrozenSet[str] = frozenset(
    {
        "fail_fast",
        "requested_audits",
        "completed_audits",
        "failed_audits",
        "unexecuted_audits",
        "not_requested_audits",
        "statuses",
    }
)

# Authoritative per-dimension AuditReport.metadata keys set by standalone auditors
# that user-supplied metadata routed through Auditor must not overwrite.
_RESERVED_REPORT_METADATA_KEYS: Dict[str, FrozenSet[str]] = {
    "coverage": frozenset(),
    "consistency": frozenset({"n_batches", "explainer_names", "target_class"}),
    "fidelity": frozenset({"k_steps", "samples_per_step", "target_class", "random_state"}),
    "stability": frozenset(
        {"perturbation_radius", "n_perturbations", "n_runs", "target_class", "random_state"}
    ),
    "manipulation": frozenset(
        {
            "task_type",
            "prediction_tolerance",
            "target_std",
            "target_class",
            "n_candidates",
            "max_accepted",
            "perturbation_radius",
            "rbo_p",
            "zero_threshold",
            "random_state",
        }
    ),
    "drift": frozenset(
        {
            "n_bins",
            "eps",
            "min_samples",
            "zero_threshold",
            "target_class",
            "features_realigned",
            "composite_scoring",
        }
    ),
}

# Expected domain/audit and external model/explainer runtime exceptions recorded as AuditFailure.
# Unexpected programming errors (e.g., AttributeError, NameError, KeyError, IndexError,
# AssertionError, ZeroDivisionError, RecursionError, MemoryError) propagate unmodified.
_EXPECTED_AUDIT_EXCEPTIONS: Tuple[type, ...] = (
    XAIAuditorError,
    RuntimeError,
    ValueError,
    TypeError,
)


def _values_conflict(val_a: Any, val_b: Any) -> bool:
    """Safely compare two parameter values (including arrays and DataFrames) for conflict."""
    if val_a is val_b:
        return False
    if (val_a is None) != (val_b is None):
        return True
    if isinstance(val_a, np.ndarray) or isinstance(val_b, np.ndarray):
        try:
            arr_a = np.asarray(val_a)
            arr_b = np.asarray(val_b)
            if arr_a.shape != arr_b.shape:
                return True
            try:
                return not bool(np.array_equal(arr_a, arr_b, equal_nan=True))
            except TypeError:
                return not bool(np.array_equal(arr_a, arr_b))
        except Exception:
            return True
    if hasattr(val_a, "equals") and hasattr(val_b, "equals") and type(val_a) is type(val_b):
        try:
            return not bool(val_a.equals(val_b))
        except Exception:
            return True
    try:
        return bool(val_a != val_b)
    except Exception:
        return True


def _normalize_audit_selection(
    audits: Optional[Union[str, Sequence[str]]],
) -> Tuple[str, ...]:
    """Validate and normalize audit selection into an ordered tuple of unique dimension names."""
    if audits is None:
        return _AVAILABLE_AUDITS

    if isinstance(audits, str):
        cleaned = audits.strip().lower()
        if cleaned == "all":
            return _AVAILABLE_AUDITS
        if cleaned in _AVAILABLE_AUDITS:
            return (cleaned,)
        raise ValidationError(
            f"Unknown audit selection '{audits}'. Valid audit dimensions are: {_AVAILABLE_AUDITS} or 'all'."
        )

    if isinstance(audits, Sequence) and not isinstance(audits, (bytes, bytearray)):
        if len(audits) == 0:
            raise ValidationError("audits selection sequence cannot be empty.")
        selected: List[str] = []
        for idx, item in enumerate(audits):
            if not isinstance(item, str):
                raise ValidationError(
                    f"audits[{idx}] must be a string audit name, got '{type(item).__name__}'."
                )
            cleaned = item.strip().lower()
            if cleaned not in _AVAILABLE_AUDITS:
                raise ValidationError(
                    f"Unknown audit dimension '{item}'. Valid audit dimensions are: {_AVAILABLE_AUDITS}."
                )
            if cleaned not in selected:
                selected.append(cleaned)
        return tuple(selected)

    raise ValidationError(
        f"audits must be None, 'all', a single audit name, or a sequence of audit names, "
        f"got '{type(audits).__name__}'."
    )


def _validate_config_mapping(
    config: Optional[Mapping[str, Mapping[str, Any]]],
    param_name: str = "config",
) -> Dict[str, Dict[str, Any]]:
    """Validate per-audit configuration mapping structure without modifying caller dictionaries."""
    if config is None:
        return {}
    if not isinstance(config, Mapping):
        raise ValidationError(
            f"{param_name} must be a mapping of audit names to parameter mappings, "
            f"got '{type(config).__name__}'."
        )

    normalized: Dict[str, Dict[str, Any]] = {}
    for raw_key, raw_val in config.items():
        if not isinstance(raw_key, str):
            raise ValidationError(
                f"{param_name} keys must be string audit names, got '{type(raw_key).__name__}'."
            )
        cleaned_key = raw_key.strip().lower()
        if cleaned_key not in _AVAILABLE_AUDITS:
            raise ValidationError(
                f"Unknown audit dimension '{raw_key}' in {param_name}. "
                f"Valid audit dimensions are: {_AVAILABLE_AUDITS}."
            )
        if raw_val is None:
            normalized[cleaned_key] = {}
        elif isinstance(raw_val, Mapping):
            normalized[cleaned_key] = dict(raw_val)
        else:
            raise ValidationError(
                f"{param_name}['{raw_key}'] must be a mapping of keyword arguments, "
                f"got '{type(raw_val).__name__}'."
            )
    return normalized


def _validate_metadata_mapping(
    metadata: Optional[Mapping[str, Any]],
    param_name: str = "metadata",
) -> Optional[Dict[str, Any]]:
    """Validate optional metadata mapping."""
    if metadata is None:
        return None
    if not isinstance(metadata, Mapping):
        raise ValidationError(
            f"{param_name} must be a mapping or None, got '{type(metadata).__name__}'."
        )
    return dict(metadata)


def _sanitize_report_metadata(
    dimension: str,
    metadata: Optional[Dict[str, Any]],
) -> Optional[Dict[str, Any]]:
    """Strip authoritative per-dimension metadata keys so user metadata cannot overwrite them."""
    if metadata is None:
        return None
    reserved = _RESERVED_REPORT_METADATA_KEYS.get(dimension, frozenset())
    sanitized = {k: v for k, v in metadata.items() if k not in reserved}
    return sanitized if sanitized else None


class Auditor:
    """
    Unified orchestrator for coordinating the six xai-auditor dimensions:
    `coverage`, `consistency`, `fidelity`, `stability`, `manipulation`, and `drift`.

    Delegates directly to the six standalone audit functions (`audit_coverage`,
    `audit_consistency`, `audit_fidelity`, `audit_stability`, `audit_manipulation`,
    `audit_drift`), preserves individual `AuditReport` instances verbatim, and
    records explicit `AuditFailure` details for expected domain/runtime failures
    while allowing independent selected audits to complete.
    """

    AVAILABLE_AUDITS: Tuple[str, ...] = _AVAILABLE_AUDITS

    def __init__(
        self,
        audits: Optional[Union[str, Sequence[str]]] = None,
        config: Optional[Mapping[str, Mapping[str, Any]]] = None,
        fail_fast: bool = False,
        metadata: Optional[Mapping[str, Any]] = None,
    ) -> None:
        if not isinstance(fail_fast, bool):
            raise ValidationError(
                f"fail_fast must be a bool, got '{type(fail_fast).__name__}'."
            )
        self._default_audits: Tuple[str, ...] = _normalize_audit_selection(audits)
        self._default_config: Dict[str, Dict[str, Any]] = _validate_config_mapping(config, param_name="config")
        self._fail_fast: bool = fail_fast
        self._default_metadata: Optional[Dict[str, Any]] = _validate_metadata_mapping(metadata, param_name="metadata")

    @property
    def default_audits(self) -> Tuple[str, ...]:
        """Return default audit dimensions configured on this Auditor."""
        return self._default_audits

    @property
    def fail_fast(self) -> bool:
        """Return whether execution aborts remaining requested audits after the first failure."""
        return self._fail_fast

    def _get_audit_callable(self, dimension: str) -> Callable[..., AuditReport]:
        """Resolve the underlying standalone audit function for `dimension`."""
        dispatch: Dict[str, Callable[..., AuditReport]] = {
            "coverage": audit_coverage,
            "consistency": audit_consistency,
            "fidelity": audit_fidelity,
            "stability": audit_stability,
            "manipulation": audit_manipulation,
            "drift": audit_drift,
        }
        return dispatch[dimension]

    def _normalize_dim_config(
        self,
        dimension: str,
        audit_fn: Callable[..., AuditReport],
        raw_cfg: Dict[str, Any],
    ) -> Dict[str, Any]:
        """
        Validate per-audit config keys, normalize documented aliases to canonical
        parameter names, and reject conflicting values within the same config mapping.
        """
        sig = inspect.signature(audit_fn)
        canonical_params = {
            name
            for name, param in sig.parameters.items()
            if param.kind != inspect.Parameter.VAR_KEYWORD
        }
        alias_map = _DIMENSION_ALIAS_TO_CANONICAL.get(dimension, {})
        allowed_params = canonical_params | set(alias_map.keys())

        unknown_keys = sorted(set(raw_cfg.keys()) - allowed_params)
        if unknown_keys:
            raise ValidationError(
                f"Invalid configuration parameter(s) for '{dimension}' audit: {unknown_keys}. "
                f"Allowed parameters: {sorted(canonical_params)}."
            )

        grouped: Dict[str, List[Tuple[str, Any]]] = {}
        normalized: Dict[str, Any] = {}
        for key, val in raw_cfg.items():
            canonical = alias_map.get(key, key)
            if canonical in alias_map.values() or key in alias_map:
                grouped.setdefault(canonical, []).append((key, val))
            else:
                normalized[canonical] = val

        for canonical, entries in grouped.items():
            base_key, base_val = entries[0]
            if len(entries) > 1:
                for other_key, other_val in entries[1:]:
                    if _values_conflict(base_val, other_val):
                        supplied_keys = sorted(k for k, _ in entries)
                        raise ValidationError(
                            f"Conflicting configuration parameters for '{dimension}' audit: "
                            f"{supplied_keys} all resolve to '{canonical}' with different values."
                        )
            normalized[canonical] = base_val

        return normalized

    def _build_audit_kwargs(
        self,
        dimension: str,
        dim_cfg: Dict[str, Any],
        shared_meta: Optional[Dict[str, Any]],
        batch: Optional[ExplanationBatch],
        batches: Optional[Sequence[ExplanationBatch]],
        reference_batch: Optional[ExplanationBatch],
        comparison_batch: Optional[ExplanationBatch],
        model: Any,
        explainer: Any,
        background_data: Any,
        evaluation_data: Any,
        y: Optional[Any],
        task: Optional[str],
        target_class: Optional[int],
        categorical_features: Optional[Sequence[Union[int, str]]],
        random_state: Optional[Union[int, np.random.RandomState]],
    ) -> Dict[str, Any]:
        """Validate required inputs and route canonical parameters for a specific audit dimension."""
        kwargs: Dict[str, Any] = {}

        if dimension == "coverage":
            eff_batch = dim_cfg["batch"] if "batch" in dim_cfg else batch
            if eff_batch is None:
                raise ValidationError("Audit 'coverage' requires 'batch' (an ExplanationBatch).")
            kwargs["batch"] = eff_batch

        elif dimension == "consistency":
            eff_batches = dim_cfg["batches"] if "batches" in dim_cfg else batches
            if eff_batches is None:
                raise ValidationError(
                    "Audit 'consistency' requires 'batches' (a sequence of at least 2 ExplanationBatch objects)."
                )
            kwargs["batches"] = eff_batches

        elif dimension == "fidelity":
            eff_batch = dim_cfg["batch"] if "batch" in dim_cfg else batch
            eff_model = dim_cfg["model"] if "model" in dim_cfg else model
            eff_bg = dim_cfg["background_data"] if "background_data" in dim_cfg else background_data
            if eff_batch is None:
                raise ValidationError("Audit 'fidelity' requires 'batch' (an ExplanationBatch).")
            if eff_model is None:
                raise ValidationError("Audit 'fidelity' requires 'model'.")
            if eff_bg is None:
                raise ValidationError("Audit 'fidelity' requires 'background_data'.")
            kwargs["batch"] = eff_batch
            kwargs["model"] = eff_model
            kwargs["background_data"] = eff_bg
            if evaluation_data is not None:
                kwargs["evaluation_data"] = evaluation_data
            if target_class is not None:
                kwargs["target_class"] = target_class
            if random_state is not None:
                kwargs["random_state"] = random_state

        elif dimension == "stability":
            eff_batch = dim_cfg["batch"] if "batch" in dim_cfg else batch
            eff_model = dim_cfg["model"] if "model" in dim_cfg else model
            eff_explainer = dim_cfg["explainer"] if "explainer" in dim_cfg else explainer
            eff_bg = dim_cfg["background_data"] if "background_data" in dim_cfg else background_data
            if eff_batch is None:
                raise ValidationError("Audit 'stability' requires 'batch' (an ExplanationBatch).")
            if eff_explainer is None:
                raise ValidationError("Audit 'stability' requires 'explainer'.")
            if eff_bg is None:
                raise ValidationError("Audit 'stability' requires 'background_data'.")
            kwargs["batch"] = eff_batch
            kwargs["model"] = eff_model
            kwargs["explainer"] = eff_explainer
            kwargs["background_data"] = eff_bg
            if evaluation_data is not None:
                kwargs["evaluation_data"] = evaluation_data
            if target_class is not None:
                kwargs["target_class"] = target_class
            if categorical_features is not None:
                kwargs["categorical_features"] = categorical_features
            if random_state is not None:
                kwargs["random_state"] = random_state

        elif dimension == "manipulation":
            eff_batch = dim_cfg["batch"] if "batch" in dim_cfg else batch
            eff_model = dim_cfg["model"] if "model" in dim_cfg else model
            eff_explainer = dim_cfg["explainer"] if "explainer" in dim_cfg else explainer
            eff_bg = dim_cfg["background_data"] if "background_data" in dim_cfg else background_data
            if eff_batch is None:
                raise ValidationError("Audit 'manipulation' requires 'batch' (an ExplanationBatch).")
            if eff_model is None:
                raise ValidationError("Audit 'manipulation' requires 'model'.")
            if eff_explainer is None:
                raise ValidationError("Audit 'manipulation' requires 'explainer'.")
            if eff_bg is None:
                raise ValidationError("Audit 'manipulation' requires 'background_data'.")
            kwargs["batch"] = eff_batch
            kwargs["model"] = eff_model
            kwargs["explainer"] = eff_explainer
            kwargs["background_data"] = eff_bg
            if evaluation_data is not None:
                kwargs["evaluation_data"] = evaluation_data
            if y is not None:
                kwargs["y"] = y
            if task is not None:
                kwargs["task"] = task
            if target_class is not None:
                kwargs["target_class"] = target_class
            if categorical_features is not None:
                kwargs["categorical_features"] = categorical_features
            if random_state is not None:
                kwargs["random_state"] = random_state

        elif dimension == "drift":
            default_ref = reference_batch if reference_batch is not None else batch
            eff_ref = dim_cfg["reference_batch"] if "reference_batch" in dim_cfg else default_ref
            eff_comp = dim_cfg["comparison_batch"] if "comparison_batch" in dim_cfg else comparison_batch
            if eff_ref is None:
                raise ValidationError("Audit 'drift' requires 'reference_batch' (or 'batch').")
            if eff_comp is None:
                raise ValidationError("Audit 'drift' requires 'comparison_batch'.")
            kwargs["reference_batch"] = eff_ref
            kwargs["comparison_batch"] = eff_comp

        # Merge canonical per-audit configuration overrides (always winning over shared inputs)
        for key, val in dim_cfg.items():
            if key == "metadata":
                continue
            kwargs[key] = val

        # Merge shared metadata with per-audit metadata, protecting authoritative report keys
        dim_meta = dim_cfg.get("metadata")
        merged_meta: Optional[Dict[str, Any]] = None
        if dim_meta is not None:
            validated_dim_meta = _validate_metadata_mapping(
                dim_meta, param_name=f"config['{dimension}']['metadata']"
            )
            assert validated_dim_meta is not None
            merged_meta = (
                {**shared_meta, **validated_dim_meta} if shared_meta else validated_dim_meta
            )
        elif shared_meta is not None:
            merged_meta = dict(shared_meta)

        sanitized_meta = _sanitize_report_metadata(dimension, merged_meta)
        if sanitized_meta is not None:
            kwargs["metadata"] = sanitized_meta

        return kwargs

    def run(
        self,
        audits: Optional[Union[str, Sequence[str]]] = None,
        *,
        batch: Optional[ExplanationBatch] = None,
        batches: Optional[Sequence[ExplanationBatch]] = None,
        reference_batch: Optional[ExplanationBatch] = None,
        comparison_batch: Optional[ExplanationBatch] = None,
        model: Any = None,
        explainer: Any = None,
        background_data: Any = None,
        evaluation_data: Any = None,
        y: Optional[Any] = None,
        task: Optional[str] = None,
        target_class: Optional[int] = None,
        categorical_features: Optional[Sequence[Union[int, str]]] = None,
        random_state: Optional[Union[int, np.random.RandomState]] = None,
        metadata: Optional[Mapping[str, Any]] = None,
        config: Optional[Mapping[str, Mapping[str, Any]]] = None,
        fail_fast: Optional[bool] = None,
    ) -> AuditRunResult:
        """
        Execute selected audits and return a structured `AuditRunResult`.

        Exception Handling Policy
        -------------------------
        - Domain errors (`XAIAuditorError` subclasses such as `ValidationError`,
          `ShapeMismatchError`, `NumericalIntegrityError`, `ConfigurationError`,
          and `AuditExecutionError`) as well as expected external model/explainer
          or invalid-input execution errors (`RuntimeError`, `ValueError`,
          `TypeError`) raised during an individual audit invocation are captured
          as `AuditFailure` records preserving the original exception instance.
        - Unexpected internal programming errors (such as `AttributeError`,
          `NameError`, `KeyError`, `IndexError`, `AssertionError`,
          `ZeroDivisionError`, `RecursionError`, or `MemoryError`) are not
          suppressed and propagate directly.

        Parameters
        ----------
        audits : Optional[Union[str, Sequence[str]]]
            Audit selection: None (uses instance default or all 6), 'all', a single
            audit name, or a sequence of dimension names.
        batch : Optional[ExplanationBatch]
            Primary explanation batch for coverage, fidelity, stability, manipulation,
            and fallback `reference_batch` for drift.
        batches : Optional[Sequence[ExplanationBatch]]
            Sequence of >= 2 explanation batches for consistency.
        reference_batch : Optional[ExplanationBatch]
            Explicit baseline explanation batch for drift (falls back to `batch`).
        comparison_batch : Optional[ExplanationBatch]
            Comparison explanation batch for drift.
        model : Any
            Trained model or prediction callable (fidelity, manipulation, and LIME stability).
        explainer : Any
            Explainer callable, `.shap_values`, or `.explain_instance` object (stability, manipulation).
        background_data : Any
            Empirical reference dataset (fidelity, stability, manipulation).
        evaluation_data : Optional[Any]
            Feature matrix/DataFrame for `batch` (fidelity, stability, manipulation).
        y : Optional[Any]
            Target values array for regression invariance tolerance (manipulation).
        task : Optional[str]
            Explicit task type ('classification' or 'regression') for manipulation.
        target_class : Optional[int]
            Class index for multiclass models (fidelity, stability, manipulation).
        categorical_features : Optional[Sequence[Union[int, str]]]
            Explicit categorical feature indices or names (stability, manipulation).
        random_state : Optional[Union[int, np.random.RandomState]]
            Optional shared seed/RandomState override for stochastic audits.
        metadata : Optional[Mapping[str, Any]]
            Optional run-level metadata dictionary. Authoritative execution keys
            and audit configuration keys cannot be overwritten by user metadata.
        config : Optional[Mapping[str, Mapping[str, Any]]]
            Optional per-audit keyword overrides, e.g. `{"fidelity": {"k_steps": 5}}`.
        fail_fast : Optional[bool]
            If True, stops executing subsequent requested audits after the first failure.
            Defaults to instance `fail_fast` (False).

        Returns
        -------
        AuditRunResult
            Combined result preserving individual `AuditReport`s verbatim and
            recording explicit execution statuses (`not_requested`, `completed`,
            `failed`, `unexecuted`) alongside any `AuditFailure` records.
        """
        if fail_fast is not None and not isinstance(fail_fast, bool):
            raise ValidationError(
                f"fail_fast must be a bool or None, got '{type(fail_fast).__name__}'."
            )
        effective_fail_fast = self._fail_fast if fail_fast is None else fail_fast

        requested_audits = (
            _normalize_audit_selection(audits) if audits is not None else self._default_audits
        )
        run_config = _validate_config_mapping(config, param_name="config")
        run_meta = _validate_metadata_mapping(metadata, param_name="metadata")

        shared_meta: Optional[Dict[str, Any]] = None
        if self._default_metadata is not None or run_meta is not None:
            shared_meta = {
                **(self._default_metadata or {}),
                **(run_meta or {}),
            }

        reports: Dict[str, AuditReport] = {}
        failures: Dict[str, AuditFailure] = {}
        statuses: Dict[str, str] = {}
        completed_list: List[str] = []
        failed_list: List[str] = []
        unexecuted_list: List[str] = []

        aborted_early = False

        for dim in requested_audits:
            if aborted_early:
                statuses[dim] = "unexecuted"
                unexecuted_list.append(dim)
                continue

            try:
                audit_fn = self._get_audit_callable(dim)
                norm_default_cfg = self._normalize_dim_config(
                    dim, audit_fn, self._default_config.get(dim, {})
                )
                norm_run_cfg = self._normalize_dim_config(
                    dim, audit_fn, run_config.get(dim, {})
                )
                merged_dim_cfg = {**norm_default_cfg, **norm_run_cfg}
                audit_kwargs = self._build_audit_kwargs(
                    dimension=dim,
                    dim_cfg=merged_dim_cfg,
                    shared_meta=shared_meta,
                    batch=batch,
                    batches=batches,
                    reference_batch=reference_batch,
                    comparison_batch=comparison_batch,
                    model=model,
                    explainer=explainer,
                    background_data=background_data,
                    evaluation_data=evaluation_data,
                    y=y,
                    task=task,
                    target_class=target_class,
                    categorical_features=categorical_features,
                    random_state=random_state,
                )
            except XAIAuditorError as exc:
                failures[dim] = AuditFailure(
                    dimension=dim,
                    error_type=type(exc).__name__,
                    message=str(exc),
                    exception=exc,
                )
                statuses[dim] = "failed"
                failed_list.append(dim)
                if effective_fail_fast:
                    aborted_early = True
                continue

            try:
                report = audit_fn(**audit_kwargs)
                if not isinstance(report, AuditReport):
                    raise AuditExecutionError(
                        f"Audit '{dim}' returned '{type(report).__name__}' instead of an AuditReport."
                    )
                reports[dim] = report
                statuses[dim] = "completed"
                completed_list.append(dim)
            except _EXPECTED_AUDIT_EXCEPTIONS as exc:
                failures[dim] = AuditFailure(
                    dimension=dim,
                    error_type=type(exc).__name__,
                    message=str(exc),
                    exception=exc,
                )
                statuses[dim] = "failed"
                failed_list.append(dim)
                if effective_fail_fast:
                    aborted_early = True

        # Mark remaining available audits that were not selected as not_requested
        for dim in _AVAILABLE_AUDITS:
            if dim not in statuses:
                statuses[dim] = "not_requested"

        filtered_shared_meta: Dict[str, Any] = {}
        if shared_meta is not None:
            filtered_shared_meta = {
                k: v for k, v in shared_meta.items() if k not in _RESERVED_RUN_METADATA_KEYS
            }

        run_result_meta: Dict[str, Any] = {
            **filtered_shared_meta,
            "fail_fast": effective_fail_fast,
            "requested_audits": requested_audits,
        }

        return AuditRunResult(
            reports=reports,
            failures=failures,
            requested_audits=requested_audits,
            completed_audits=tuple(completed_list),
            failed_audits=tuple(failed_list),
            unexecuted_audits=tuple(unexecuted_list),
            statuses=statuses,
            metadata=run_result_meta,
        )
