# Data Model & Ingestion

Every audit in `xai-auditor` consumes one or more validated, immutable {class}`~xai_auditor.ExplanationBatch` objects rather than raw framework-specific return types. This separates explanation parsing from audit computation and ensures that dense explainers (such as SHAP) and sparse local explainers (such as LIME) share a common, auditable representation.

---

## `ExplanationBatch`

```python
ExplanationBatch(
    values,
    feature_names=None,
    explainer_name="custom",
    target_class=None,
    evaluated_mask=None,
    metadata=None,
)
```

### Parameters

- **`values`** (`Any`): Array-like 2D attribution matrix convertible to `numpy.float64` with shape `(n_instances, n_features)`, containing at least 1 instance and 1 feature. `NaN` and `Inf` entries are permitted at construction time so that {func}`~xai_auditor.audit_coverage` can detect and quantify them rather than failing before an audit runs.
- **`feature_names`** (`Optional[Sequence[str]]`, default `None`): Canonical feature names matching `n_features`. When `None`, `xai-auditor` generates `("feature_0", "feature_1", ..., f"feature_{n_features - 1}")`.
- **`explainer_name`** (`str`, default `"custom"`): Identifier string for the generating explainer (for example `"shap"`, `"lime"`, or a custom label), coerced via `str(explainer_name)`.
- **`target_class`** (`Optional[int]`, default `None`): Non-negative class index (`int` or NumPy integer, `>= 0`) for multiclass explanations, or `None` for regression or single-output binary explanations. Booleans are rejected with {exc}`~xai_auditor.ValidationError`, non-integer values raise `TypeError`, and negative integers raise {exc}`~xai_auditor.ValidationError`.
- **`evaluated_mask`** (`Optional[Any]`, default `None`): Optional 2D boolean (or boolean-convertible) array matching `values.shape`, where `True` indicates an intentionally evaluated feature and `False` indicates an intentionally unevaluated feature.
- **`metadata`** (`Optional[Dict[str, Any]]`, default `None`): Optional contextual metadata copied into the batch.

### Properties

| Property | Type | Description |
| --- | --- | --- |
| `values` | `np.ndarray` | Read-only 2D `float64` attribution matrix `(n_instances, n_features)` |
| `feature_names` | `Tuple[str, ...]` | Immutable tuple of validated feature names |
| `explainer_name` | `str` | Explainer identifier string |
| `target_class` | `Optional[int]` | Non-negative target class index, or `None` |
| `evaluated_mask` | `Optional[np.ndarray]` | Read-only 2D `bool` mask `(n_instances, n_features)`, or `None` for dense batches |
| `metadata` | `Dict[str, Any]` | Shallow copy of the batch metadata dictionary |
| `shape` | `Tuple[int, int]` | `(n_instances, n_features)` |
| `n_instances` | `int` | Number of explained instances (rows) |
| `n_features` | `int` | Number of features (columns) |
| `is_sparse` | `bool` | `True` only when `evaluated_mask` is present and contains at least one `False` entry |

---

## Immutability and Construction-Time Validation

`ExplanationBatch` uses `__slots__` and enforces immutability at both the object and array levels:

1. **Attribute protection**: Setting or deleting any attribute (`batch.explainer_name = ...`, `del batch.values`) raises `AttributeError`.
2. **Defensive array copying**: Both `values` and `evaluated_mask` are copied during `__init__` and marked read-only (`array.flags.writeable = False`). Mutating the original NumPy array after creating the batch does not affect `batch.values`, and attempting in-place assignment on `batch.values` or `batch.evaluated_mask` raises `ValueError: assignment destination is read-only`.
3. **Metadata isolation**: Accessing `batch.metadata` returns a fresh shallow copy (`dict(self._metadata)`), so top-level key edits on the returned dictionary do not modify the batch's stored metadata.

```{note}
**Why `ExplanationBatch` allows `NaN`/`Inf` while perturbation audits reject them**

{func}`~xai_auditor.core.validation.validate_2d_array` supports `allow_nan` and `allow_inf` flags. `ExplanationBatch` constructs with `allow_nan=True` and `allow_inf=True` so broken attributions can still be ingested and audited by {func}`~xai_auditor.audit_coverage` (which reports `nan_count`, `inf_count`, and `CRITICAL` findings). In contrast, perturbation-based audits ({func}`~xai_auditor.audit_fidelity`, {func}`~xai_auditor.audit_stability`, and {func}`~xai_auditor.audit_manipulation`) check evaluated entries up front and raise {exc}`~xai_auditor.NumericalIntegrityError` if `NaN` or `Inf` values appear among evaluated entries.
```

---

## Native Ingestion: `from_shap()` and `from_lime()`

Top-level helpers {func}`~xai_auditor.from_shap` and {func}`~xai_auditor.from_lime` adapt official SHAP and LIME outputs into `ExplanationBatch` instances without coupling the rest of `xai-auditor` to those libraries.

### SHAP Ingestion (`from_shap`)

```python
from_shap(
    explanation,
    target_class=None,
    feature_names=None,
    metadata=None,
) -> ExplanationBatch
```

- **Accepted inputs**: An official `shap.Explanation` instance (or any non-`None` object exposing `.values`, with optional `.feature_names` and `.base_values`) or a 2D/3D NumPy `ndarray`.
- **Defaults applied**: Sets `explainer_name="shap"` and `evaluated_mask=None` (SHAP is treated as a dense explainer where all features are evaluated).
- **Feature-name resolution**: Explicit `feature_names` argument takes precedence; otherwise `from_shap` reads `explanation.feature_names` if present and non-`None`; otherwise `ExplanationBatch` generates `feature_0`, `feature_1`, ...
- **Base values**: If `explanation.base_values` is present, `from_shap` stores `base_values` in `batch.metadata["base_values"]` (as a Python list for 0D/1D arrays, or as `.shape` for higher-dimensional arrays).

#### 2D vs. 3D SHAP Attributions and `target_class`

SHAP outputs take different shapes depending on model type and explainer configuration:

- **2D SHAP input (`(n_instances, n_features)`)**: Common for regression models or single-output binary models. `from_shap` stores the 2D array directly. `target_class` is optional; if omitted, `batch.target_class` is `None`; if provided, it is validated and stored as an integer on `batch.target_class`.
- **3D SHAP input (`(n_instances, n_features, n_classes)`)**: Common for multiclass classifiers (and binary classifiers returning two class columns with `predict_proba`). In this case **`target_class` is mandatory**. `from_shap` **never** silently defaults to class `0`:
  - Omitting `target_class` raises {exc}`~xai_auditor.ValidationError`.
  - Passing `target_class < 0` or `target_class >= n_classes` raises {exc}`~xai_auditor.ShapeMismatchError`.
  - Passing a valid index slices `values[:, :, target_class]` into a 2D batch with `batch.target_class == target_class`.
- **Other dimensionalities (`1D`, `>= 4D`)**: Raise {exc}`~xai_auditor.ShapeMismatchError`.

```python
import numpy as np
from xai_auditor import from_shap

# 3D multiclass attribution array (4 instances, 3 features, 3 classes)
rng = np.random.default_rng(7)
shap_3d = rng.normal(size=(4, 3, 3))

# Raises ValidationError if target_class is omitted; explicit slice selects class 2:
batch_c2 = from_shap(shap_3d, target_class=2, feature_names=["a", "b", "c"])
assert batch_c2.shape == (4, 3)
assert batch_c2.target_class == 2
assert batch_c2.is_sparse is False
```

```{note}
If an older SHAP API returns a legacy Python `list` of 2D arrays (`[class0_2d, class1_2d, ...]`) rather than a `shap.Explanation` or 3D `ndarray`, stack it along the last axis (`np.stack(shap_values, axis=-1)`) before passing it to `from_shap(..., target_class=...)`. Notice that {func}`~xai_auditor.audit_stability` and {func}`~xai_auditor.audit_manipulation` also stack legacy list-of-2D outputs automatically when coercing explainer return values during perturbation runs.
```

---

### LIME Ingestion (`from_lime`)

```python
from_lime(
    explanations,
    feature_names,
    target_class=None,
    metadata=None,
) -> ExplanationBatch
```

- **Accepted inputs**: A single `lime.explanation.Explanation` instance or a non-empty `list`/`tuple` of LIME explanations exposing `.available_labels()` or `.as_map()`.
- **Mandatory `feature_names`**: Unlike `from_shap`, `feature_names` is **required** (non-empty) for `from_lime` because sparse LIME explanations omit unevaluated features and do not carry full dataset schema ordering on their own.
- **Mapping entries from `as_map()`**: For each instance and selected label, `from_lime` reads `(feature_id, weight)` pairs from `exp.as_map()[selected_label]`:
  - Integer `feat_id` values index directly into `feature_names` (raising {exc}`~xai_auditor.ShapeMismatchError` if `< 0` or `>= len(feature_names)`).
  - String `feat_id` values match exact canonical feature names first, and otherwise match a unique feature name contained in a discretized rule string (such as `"income <= 50.0"`), raising {exc}`~xai_auditor.ValidationError` if zero or multiple feature names match.
- **Defaults applied**: Sets `explainer_name="lime"` and constructs a 2D boolean `evaluated_mask`.

#### LIME Target-Class Selection

`from_lime` inspects `available_labels()` (falling back to `as_map().keys()`) on each explanation:

- **Multiple available labels (`len(avail_labels) > 1`)**: `target_class` is **mandatory**. Omitting `target_class` raises {exc}`~xai_auditor.ValidationError` rather than silently selecting an arbitrary label. Passing a `target_class` not present in `avail_labels` raises {exc}`~xai_auditor.ShapeMismatchError`.
- **Single available label (`len(avail_labels) == 1`) with `target_class=None`**: Allowed when every explanation in the batch shares that exact same single label (otherwise raises {exc}`~xai_auditor.ValidationError` for inconsistent target labels across instances). Note that when `target_class=None` is passed in this case, `batch.target_class` remains `None`.
- **Explicit `target_class` provided**: Must be an integer present in every explanation's available labels, and sets `batch.target_class = int(target_class)`.

---

## `evaluated_mask` and Sparse LIME Semantics

By default, `LimeTabularExplainer.explain_instance(..., num_features=k)` estimates a sparse local linear surrogate over only `k` selected features out of the full `n_features` dataset.

When `from_lime()` converts sparse explanations into a dense `(n_instances, n_features)` array:

- Both `values_matrix` (initialized to `0.0`) and `evaluated_mask_matrix` (initialized to `False`) have shape `(n_instances, n_features)`.
- Only features actually returned in `exp.as_map()[selected_label]` receive `evaluated_mask_matrix[i, feat_idx] = True` and their corresponding float weight in `values_matrix[i, feat_idx]`.
- Entries with `evaluated_mask[i, j] == False` represent **intentionally unevaluated features, not genuine zero attributions**.

Every audit dimension handles `evaluated_mask` according to this contract:

- **Coverage ({func}`~xai_auditor.audit_coverage`)**: Computes FCR, `NaN`/`Inf` counts, degeneracy rate, and Gini sparsity strictly across `evaluated_mask == True`. Unevaluated entries (`False`) never count as missing values or zero attributions, and rows with zero evaluated features are reported as unassessed (`INFO`) rather than degenerate all-zero vectors.
- **Consistency ({func}`~xai_auditor.audit_consistency`)**: Compares pairwise rankings only over features that are **both evaluated (`True`) and finite** in both batches (`common_features`), preventing unevaluated LIME features from distorting RBO, Jaccard, Spearman, or Kendall's *W* comparisons against dense explainers such as SHAP.
- **Fidelity ({func}`~xai_auditor.audit_fidelity`)**: Restricts feature deletion/insertion ranking and monotonicity evaluation to finite evaluated features per instance.
- **Stability & Manipulation ({func}`~xai_auditor.audit_stability`, {func}`~xai_auditor.audit_manipulation`)**: Restricts L2 distance norms and RBO ranking comparisons between baseline and perturbed explanations to commonly evaluated finite features `C`.
- **Drift ({func}`~xai_auditor.audit_drift`)**: Evaluates per-feature PSI, Wasserstein distances, and non-finite checks only over entries with `evaluated_mask[:, j] == True`.

---

## Feature-Name Alignment and Metadata

### Canonical Feature-Name Rules

All feature names pass through {func}`~xai_auditor.core.validation.validate_feature_names`:

1. **String coercion & whitespace trimming**: Names are normalized via `str(name).strip()`.
2. **No empty names**: Blank or whitespace-only names raise {exc}`~xai_auditor.ValidationError`.
3. **Count verification**: `len(feature_names)` must match `values.shape[1]`; mismatches raise {exc}`~xai_auditor.ShapeMismatchError`.
4. **Uniqueness (case-sensitive)**: Duplicate names after stripping (such as `["age", " age ", "debt"]`) raise {exc}`~xai_auditor.ValidationError`, while distinct cases (`["Age", "age"]`) remain distinct and valid.

### How Downstream Audits Align Features

- **Cross-explainer consistency**: {func}`~xai_auditor.audit_consistency` matches features per instance by canonical feature name (`batch.feature_names`), so batches whose column orders differ can still be compared cleanly as long as they share the same `n_instances` and compatible `target_class`.
- **Attribution drift**: {func}`~xai_auditor.audit_drift` requires `reference_batch` and `comparison_batch` to have the exact same feature count and set of feature names, automatically reordering `comparison_batch` columns to match `reference_batch.feature_names` when their column orders differ.
- **Tabular DataFrames in interactive audits**: When `pandas` is installed and you pass a `pandas.DataFrame` as `background_data` or `evaluation_data` to `audit_fidelity`, `audit_stability`, or `audit_manipulation`, columns are validated against `batch.feature_names` and reordered automatically if needed. For NumPy arrays, feature matching is positional and must match `batch.n_features`.

---

## Validation Behavior and Exception Hierarchy

`xai-auditor` defines a structured exception hierarchy in `xai_auditor.core.exceptions` (also re-exported at top level):

```text
XAIAuditorError
├── ValidationError
│   ├── ShapeMismatchError
│   └── NumericalIntegrityError
├── ConfigurationError
└── AuditExecutionError
```

Typical triggers during data construction and ingestion:

| Condition | Exception Raised |
| --- | --- |
| `values` / `explanation` / `explanations` is `None`, non-numeric, empty (`0` rows/cols), or `from_lime` missing `feature_names` | {exc}`~xai_auditor.ValidationError` |
| 3D SHAP or multi-label LIME input missing explicit `target_class`, or `target_class` is `bool` / `< 0` | {exc}`~xai_auditor.ValidationError` |
| Empty or duplicate `feature_names` (after whitespace stripping) | {exc}`~xai_auditor.ValidationError` |
| Wrong array dimensionality (e.g., 1D or >=4D), `feature_names` length mismatch, `evaluated_mask` shape mismatch, or out-of-bounds `target_class` | {exc}`~xai_auditor.ShapeMismatchError` (subclass of `ValidationError`) |
| `NaN` or `Inf` encountered where forbidden (e.g., `validate_2d_array(..., allow_nan=False)` or evaluated entries in `fidelity`/`stability`/`manipulation`) | {exc}`~xai_auditor.NumericalIntegrityError` (subclass of `ValidationError`) |
| Non-integer `target_class` (such as `"1"` or `1.5`) | `TypeError` |
| Attempting to modify or delete attributes on `ExplanationBatch` | `AttributeError` |
| Attempting in-place assignment to `batch.values` or `batch.evaluated_mask` | `ValueError` |

See {doc}`../api/core` for full autodoc signatures of {class}`~xai_auditor.ExplanationBatch`, {func}`~xai_auditor.from_shap`, {func}`~xai_auditor.from_lime`, validation helpers, and exceptions.
