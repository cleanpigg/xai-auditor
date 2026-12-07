# Auditor Orchestrator

{class}`~xai_auditor.Auditor` coordinates any subset of the six diagnostic dimensions (`coverage`, `consistency`, `fidelity`, `stability`, `manipulation`, `drift`) through a single entry point, returning an immutable {class}`~xai_auditor.AuditRunResult`.

`Auditor` **delegates directly** to the six standalone audit functions (`audit_coverage`, `audit_consistency`, `audit_fidelity`, `audit_stability`, `audit_manipulation`, `audit_drift`). It preserves each returned {class}`~xai_auditor.AuditReport` verbatim and **never computes or injects an aggregate composite score**.

---

## Constructor & Defaults

```python
from xai_auditor import Auditor

auditor = Auditor(
    audits=None,
    config=None,
    fail_fast=False,
    metadata=None,
)
```

See also the API reference: {class}`xai_auditor.Auditor`.

| Parameter | Type | Default | Behavior |
| --- | --- | --- | --- |
| `audits` | `Optional[Union[str, Sequence[str]]]` | `None` | Default dimensions to execute. `None` or `"all"` selects all six dimensions in canonical order (`Auditor.AVAILABLE_AUDITS`). Accepts a single dimension name or a non-empty sequence of dimension names (case-insensitive, deduplicated in order). Empty sequences, non-strings, or unknown names raise {exc}`~xai_auditor.ValidationError`. |
| `config` | `Optional[Mapping[str, Mapping[str, Any]]]` | `None` | Optional default per-dimension keyword argument mappings (for example `{"fidelity": {"k_steps": 5}, "drift": {"n_bins": 5}}`). Dimension keys are validated eagerly; per-dimension parameter keys inside each sub-mapping are validated when that dimension executes. |
| `fail_fast` | `bool` | `False` | If `True`, aborts remaining requested audits after the first dimension failure and marks remaining requested dimensions `"unexecuted"`. Non-boolean values raise {exc}`~xai_auditor.ValidationError`. |
| `metadata` | `Optional[Mapping[str, Any]]` | `None` | Default run-level metadata dictionary merged into `AuditRunResult.metadata` and forwarded into each completed `AuditReport.metadata` (excluding protected keys). |

Inspect configured defaults via read-only properties:

- `Auditor.AVAILABLE_AUDITS`: `("coverage", "consistency", "fidelity", "stability", "manipulation", "drift")`
- `auditor.default_audits`: Tuple of normalized default dimension names.
- `auditor.fail_fast`: Boolean default fail-fast setting.

---

## `Auditor.run()` Signature & Accepted Inputs

```python
result = auditor.run(
    audits=None,
    *,
    batch=None,
    batches=None,
    reference_batch=None,
    comparison_batch=None,
    model=None,
    explainer=None,
    background_data=None,
    evaluation_data=None,
    y=None,
    task=None,
    target_class=None,
    categorical_features=None,
    random_state=None,
    metadata=None,
    config=None,
    fail_fast=None,
) -> AuditRunResult
```

Only `audits` may be passed positionally; all data, model, explainer, and configuration arguments are keyword-only.

### Shared Input Routing by Dimension

Passing inputs intended for an unselected dimension does not interfere with selected dimensions (for example, `auditor.run(audits=["coverage", "drift"], batch=b1, comparison_batch=b2, model="unused")` succeeds without touching `model`). When a dimension executes, `Auditor` constructs its keyword arguments as follows:

| Dimension | Required Inputs | Optional Shared Inputs Forwarded | Notes & Fallbacks |
| --- | --- | --- | --- |
| `coverage` | `batch` | — | Additional parameters (`zero_threshold`) pass via `config["coverage"]`. |
| `consistency` | `batches` (`>= 2`) | — | Additional parameters (`top_k`, `rbo_p`) pass via `config["consistency"]`. |
| `fidelity` | `batch`, `model`, `background_data` | `evaluation_data`, `target_class`, `random_state` | Optional shared params are forwarded only when non-`None` (so standalone defaults like `random_state=42` apply when omitted). |
| `stability` | `batch`, `explainer`, `background_data` | `model`, `evaluation_data`, `target_class`, `categorical_features`, `random_state` | `model` is forwarded unconditionally (`None` is valid for callable or `.shap_values` explainers; required for LIME). |
| `manipulation` | `batch`, `model`, `explainer`, `background_data` | `evaluation_data`, `y`, `task`, `target_class`, `categorical_features`, `random_state` | `y` is required when the resolved task is `"regression"`. |
| `drift` | `reference_batch` (or `batch`), `comparison_batch` | — | Uses `reference_batch` if provided, otherwise falls back to `batch`. |

---

## Per-Dimension `config`, Precedence, and Parameter Aliases

Per-dimension `config` overrides shared arguments for that dimension without affecting sibling dimensions:

1. **Run `audits` selection**: `run(audits=...)` overrides `Auditor(audits=...)` when non-`None`.
2. **Run `fail_fast`**: `run(fail_fast=...)` overrides `Auditor(fail_fast=...)` when non-`None`.
3. **Config merge**: For each dimension `dim`, `Auditor` merges `Auditor(config=...)` and `run(config=...)` (`{**default_dim_cfg, **run_dim_cfg}`), so run-level keys override constructor keys.
4. **Config vs. shared parameters**: Any canonical key present in the merged per-dimension `config[dim]` overwrites the corresponding shared argument passed to `run(...)`—including an explicit `None` such as `config={"fidelity": {"target_class": None}}`.
5. **Parameter aliases**: Before calling the standalone auditor, `Auditor` normalizes supported backward-compatibility aliases inside `config[dim]`:
   - `fidelity` and `stability`: `X`, `X_eval`, `data` -> `evaluation_data`
   - `manipulation`: `X`, `X_eval`, `data` -> `evaluation_data`; `y_bg`, `y_train`, `y_background`, `targets` -> `y`
   - Supplying both an alias and its canonical name (or two aliases) inside the *same* `config[dim]` mapping with different values raises {exc}`~xai_auditor.ValidationError` (`"Conflicting configuration parameters..."`). Supplying equal values succeeds.
   - Supplying an unknown parameter key inside `config[dim]` raises {exc}`~xai_auditor.ValidationError` when `dim` executes.

### Reserved Metadata Protection

Metadata dictionaries merge at two levels—with authoritative run-state and audit-configuration keys protected against accidental or deliberate spoofing:

- **`AuditRunResult.metadata`**: Merges `Auditor(metadata=...)` and `run(metadata=...)`, filters out `_RESERVED_RUN_METADATA_KEYS` (`fail_fast`, `requested_audits`, `completed_audits`, `failed_audits`, `unexecuted_audits`, `not_requested_audits`, `statuses`), and stores the actual `fail_fast` and `requested_audits`.
- **Per-dimension `AuditReport.metadata`**: Merges shared metadata with `config[dim]["metadata"]`, strips dimension-specific authoritative keys (such as `k_steps`, `samples_per_step`, `n_batches`, `explainer_names`, `n_perturbations`, `n_runs`, `task_type`, `prediction_tolerance`, `n_bins`, `composite_scoring`, and `target_class`), and forwards custom tags cleanly.

---

## Execution Flow, Failure Capture, and `fail_fast`

`Auditor.run()` separates **top-level orchestrator validation** from **per-dimension audit execution**:

- **Top-level pre-validation errors raise immediately**: Malformed `audits`, `config`, `metadata`, or `fail_fast` arguments to `Auditor(...)` or `Auditor.run(...)` raise {exc}`~xai_auditor.ValidationError` directly before running any dimension.
- **Expected per-dimension errors become `AuditFailure` records**: Once dimension dispatch starts, any {exc}`~xai_auditor.XAIAuditorError` subclass (`ValidationError`, `ShapeMismatchError`, `NumericalIntegrityError`, `ConfigurationError`, `AuditExecutionError`) as well as expected model/explainer/input errors (`RuntimeError`, `ValueError`, `TypeError`) is captured as an {class}`~xai_auditor.AuditFailure` storing `(dimension, error_type, message, exception)`—preserving the original exception object intact.
- **Unexpected programming errors propagate unmodified**: Internal Python bugs such as `AttributeError`, `NameError`, `KeyError`, `IndexError`, `AssertionError`, `ZeroDivisionError`, `RecursionError`, or `MemoryError` are never swallowed into `AuditFailure`.
- **Completed vs. Assessed**: If an audit runs without raising an error and returns an `AuditReport` with `is_assessed=False` (for example, all features masked out or zero accepted prediction-invariant candidates), its execution status is **`"completed"`**, not `"failed"`.

### How `fail_fast` Shapes `AuditRunResult.statuses`

Every known dimension (`Auditor.AVAILABLE_AUDITS`) receives exactly one of four statuses in `result.statuses`:

| Status | Meaning | Tuple Containing Dimension |
| --- | --- | --- |
| `"completed"` | Audit returned an `AuditReport` (`is_assessed=True` or `False`). | `result.completed_audits` |
| `"failed"` | Audit raised a missing-input or expected domain/runtime exception. | `result.failed_audits` |
| `"unexecuted"` | Audit was requested, but skipped because `fail_fast=True` halted after an earlier failure. | `result.unexecuted_audits` |
| `"not_requested"` | Audit was not in `requested_audits`. | `result.not_requested_audits` |

Summary flags on `AuditRunResult`:

- `all_succeeded`: `True` only when every requested dimension finished in `completed_audits` with zero `failed_audits` and zero `unexecuted_audits`.
- `partial_success`: `True` when `len(completed_audits) > 0` **and** at least one requested audit is in `failed_audits` or `unexecuted_audits` (note: if the very first requested audit fails under `fail_fast=True`, `completed_audits` is empty so `partial_success` is `False`).

---

## `AuditRunResult` Structure & Inspection Helpers

`AuditRunResult` is a frozen dataclass with no `score` or `overall_score` field:

| Attribute / Method | Type / Signature | Description |
| --- | --- | --- |
| `reports` | `Dict[str, AuditReport]` | Mapping from completed dimension name to its verbatim `AuditReport`. |
| `failures` | `Dict[str, AuditFailure]` | Mapping from failed dimension name to its `AuditFailure`. |
| `requested_audits` | `Tuple[str, ...]` | Ordered tuple of dimensions requested for the run. |
| `completed_audits` | `Tuple[str, ...]` | Subset of requested dimensions that produced an `AuditReport`. |
| `failed_audits` | `Tuple[str, ...]` | Subset of requested dimensions that raised an expected error. |
| `unexecuted_audits` | `Tuple[str, ...]` | Requested dimensions skipped after a `fail_fast=True` failure. |
| `not_requested_audits` | `Tuple[str, ...]` (property) | Known dimensions not requested in this run. |
| `statuses` | `Dict[str, str]` | Status map covering all six known dimensions. |
| `metadata` | `Dict[str, Any]` | Run-level metadata including authoritative `fail_fast` and `requested_audits`. |
| `get_report(dimension)` | `Optional[AuditReport]` | Returns `reports.get(dimension)`. |
| `get_failure(dimension)` | `Optional[AuditFailure]` | Returns `failures.get(dimension)`. |
| `to_json(...)` / `to_html(...)` / `to_file(...)` / `__str__()` | — | Export and display methods documented in {doc}`reporting`. |

---

## Practical Multi-Audit & Failure-Inspection Example

```python
import numpy as np
from xai_auditor import Auditor, ExplanationBatch

rng = np.random.default_rng(7)
features = ["age", "income", "utilization", "tenure"]
weights = np.array([2.0, -1.5, 0.8, 0.2])

def prob_model(X):
    logits = np.asarray(X, dtype=float) @ weights
    p1 = 1.0 / (1.0 + np.exp(-logits))
    return np.column_stack([1.0 - p1, p1])

def lin_explainer(X):
    return np.asarray(X, dtype=float) * weights

X_bg = rng.normal(size=(40, 4))
X_eval = rng.normal(size=(6, 4))

batch_primary = ExplanationBatch(lin_explainer(X_eval), feature_names=features, explainer_name="linear_a")
batch_secondary = ExplanationBatch(lin_explainer(X_eval) * 0.9, feature_names=features, explainer_name="linear_b")
batch_comp = ExplanationBatch(lin_explainer(rng.normal(0.8, 1.2, size=(10, 4))), feature_names=features, explainer_name="linear_a")

# 1. Run all six dimensions with shared and per-dimension settings
full_run = Auditor(metadata={"run_id": "demo-01"}).run(
    audits="all",
    batch=batch_primary,
    batches=[batch_primary, batch_secondary],
    comparison_batch=batch_comp,
    model=prob_model,
    explainer=lin_explainer,
    background_data=X_bg,
    evaluation_data=X_eval,
    config={
        "fidelity": {"k_steps": 3, "samples_per_step": 10},
        "stability": {"n_perturbations": 4, "n_runs": 2, "random_state": 7},
        "manipulation": {"n_candidates": 15, "max_accepted": 2, "random_state": 7},
        "drift": {"n_bins": 5},
    },
)

print("All succeeded:", full_run.all_succeeded)
print("Completed:", full_run.completed_audits)
print("Manipulation score:", full_run.get_report("manipulation").score)
print("Fidelity del AOPC:", round(full_run.get_report("fidelity").metrics["aopc_deletion"], 4))

# 2. Partial failure when a downstream input is incompatible (non-fail-fast vs fail-fast)
bad_comp = ExplanationBatch(np.ones((5, 2)), feature_names=["x", "y"])

partial_run = Auditor(fail_fast=False).run(
    audits=["coverage", "drift", "consistency"],
    batch=batch_primary,
    batches=[batch_primary, batch_secondary],
    comparison_batch=bad_comp,
)
print("Partial success:", partial_run.partial_success)
print("Statuses:", partial_run.statuses)
drift_fail = partial_run.get_failure("drift")
print("Drift error:", drift_fail.error_type, "|", drift_fail.message)
```

Observed output:

```text
All succeeded: True
Completed: ('coverage', 'consistency', 'fidelity', 'stability', 'manipulation', 'drift')
Manipulation score: 97
Fidelity del AOPC: -0.0273
Partial success: True
Statuses: {'coverage': 'completed', 'drift': 'failed', 'consistency': 'completed', 'fidelity': 'not_requested', 'stability': 'not_requested', 'manipulation': 'not_requested'}
Drift error: ShapeMismatchError | Feature count mismatch: reference_batch has 4 features, comparison_batch has 2 features.
```

---

## Standalone Functions vs. `Auditor`

| Aspect | Standalone `audit_<dim>(...)` | `Auditor.run(...)` |
| --- | --- | --- |
| **Return type** | Single `AuditReport` | Combined `AuditRunResult` |
| **Underlying audit math** | Canonical implementation | Identical (`result.get_report(dim) == audit_<dim>(...)` verbatim when same parameters/metadata apply) |
| **Domain / runtime error behavior** | Raises exception directly to caller | Captures expected errors (`XAIAuditorError`, `RuntimeError`, `ValueError`, `TypeError`) into `AuditFailure`; propagates unexpected internal bugs |
| **Metadata handling** | Directly merges `metadata` (overriding `batch.metadata` only where specified) | Merges shared + per-dimension metadata while stripping reserved config/execution keys |
| **Multi-dimension status tracking** | Not applicable | Tracks `completed`, `failed`, `unexecuted`, and `not_requested` across all six dimensions |
