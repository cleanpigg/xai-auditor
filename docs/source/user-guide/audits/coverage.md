# Coverage (`audit_coverage`)

## Purpose

{func}`~xai_auditor.audit_coverage` performs static operational completeness, numerical integrity, degeneracy, and sparsity checks on a single {class}`~xai_auditor.ExplanationBatch`.

It answers:

- **Are evaluated attributions numerically valid (`finite`, no `NaN` or `Inf`)?**
- **How many evaluated instances collapsed to degenerate all-zero (or near-zero) attribution vectors?**
- **How concentrated or diffuse are attribution magnitudes across each instance's evaluated features (Gini sparsity)?**

Coverage checks whether explanations were produced in usable numerical form; **it does not evaluate whether attributions are faithful to the model, stable, or substantively accurate**.

---

## Signature & Inputs

```python
from xai_auditor import audit_coverage

audit_coverage(
    batch,
    zero_threshold=1e-12,
    metadata=None,
) -> AuditReport
```

See also the API reference: {func}`xai_auditor.audit_coverage`.

### Parameters

| Parameter | Type | Default | Description |
| --- | --- | --- | --- |
| `batch` | `ExplanationBatch` | *Required* | Immutable attribution batch of shape `(n_instances, n_features)`. |
| `zero_threshold` | `float` | `1e-12` | Non-negative finite threshold (`>= 0.0`). Entries with `|a| <= zero_threshold` count as zero attributions for degeneracy and zero-feature diagnostics. Booleans, negative values, and non-finite floats are rejected. |
| `metadata` | `Optional[Dict[str, Any]]` | `None` | Optional dictionary merged on top of a copy of `batch.metadata` into `report.metadata`. |

### Raises

- {exc}`~xai_auditor.ValidationError`: If `batch` is not an {class}`~xai_auditor.ExplanationBatch` or `zero_threshold` is boolean, non-numeric, negative, or non-finite.

---

## Methodology & Implemented Metrics

Let `eval_mask` be `batch.evaluated_mask` if present, or an all-`True` boolean array of shape `(n_instances, n_features)` for dense batches. All calculations ignore entries where `eval_mask[i, j] == False`:

1. **Numerical integrity & Feature Coverage Ratio (FCR)**:
   - Over all `total_evaluated_entries = sum(eval_mask)` entries: counts `nan_count`, `pos_inf_count`, `neg_inf_count`, `inf_count = pos_inf_count + neg_inf_count`, and `finite_evaluated_count`.
   - `feature_coverage_ratio = finite_evaluated_count / total_evaluated_entries` (or `None` if `total_evaluated_entries == 0`).
   - `nan_rate = nan_count / total_evaluated_entries` (`0.0` if `total_evaluated_entries == 0`), and `inf_rate = inf_count / total_evaluated_entries` (`0.0` if `total_evaluated_entries == 0`).

2. **Empty vs. assessable instances**:
   - An instance `i` with `sum(eval_mask[i]) == 0` is recorded in `empty_evaluation_instances_count` (`per_instance_fcr[i] = None`, `per_instance_gini[i] = None`) and excluded from degeneracy and Gini aggregation.
   - All remaining instances (`assessable_instance_count`) have at least one evaluated feature.

3. **Degeneracy check**:
   - For each assessable instance `i`, inspect the finite evaluated entries `finite_eval = values[i][eval_mask[i] & isfinite(values[i])]`.
   - If `finite_eval.size > 0` and every entry satisfies `|v| <= zero_threshold`, instance `i` is counted as both an all-zero vector (`all_zero_instance_count`) and a degenerate instance (`degenerate_instance_count`).
   - Note: Equal non-zero attributions (such as `[0.25, 0.25, 0.25, 0.25]`) are **not** flagged as degenerate—they carry uniform non-zero magnitude (`gini = 0.0`) rather than zero explanatory signal.
   - `degeneracy_rate = degenerate_instance_count / assessable_instance_count` (or `None` if `assessable_instance_count == 0`).

4. **Gini sparsity coefficient**:
   - Computed per instance over finite evaluated magnitudes `y = sort(|finite_eval|)` (only for instances with `finite_eval.size > 0`; instances whose evaluated entries are all `NaN`/`Inf` yield `per_instance_gini[i] = None`):
     - If `len(y) <= 1` or `sum(y) <= 1e-15`, `gini = 0.0`.
     - Otherwise `gini = clamp((2 * sum(k * y_k) / (n * sum(y))) - (n + 1) / n, 0.0, 1.0)` for `k = 1..n`.
   - `gini_coefficient` is the mean of non-`None` per-instance Gini values, or `None` if no instance has at least one finite evaluated entry.

### Returned `metrics` Keys

| Key | Type | Meaning |
| --- | --- | --- |
| `feature_coverage_ratio` | `Optional[float]` | `finite_evaluated_entries / total_evaluated_entries` (`None` if `total_evaluated_entries == 0`). |
| `gini_coefficient` | `Optional[float]` | Mean discrete Gini across instances with `>= 1` finite evaluated entry (`0.0` uniform/all-zero, `1.0` single-feature concentration). |
| `n_instances` | `int` | Total rows in `batch`. |
| `n_features` | `int` | Total columns in `batch`. |
| `assessable_instance_count` | `int` | Instances with `>= 1` evaluated feature. |
| `total_evaluated_entries` | `int` | Total entries where `evaluated_mask == True`. |
| `finite_evaluated_entries` | `int` | Count of finite evaluated entries. |
| `nan_count` / `nan_rate` | `int` / `float` | Count and proportion of `NaN` among evaluated entries. |
| `pos_inf_count` / `neg_inf_count` / `inf_count` / `inf_rate` | `int` / `float` | Counts (`+inf`, `-inf`, total `inf`) and rate among evaluated entries. |
| `degenerate_instance_count` | `int` | Assessable instances where all finite evaluated entries satisfy `|v| <= zero_threshold`. |
| `degeneracy_rate` | `Optional[float]` | `degenerate_instance_count / assessable_instance_count` (`None` if `0` assessable instances). |
| `all_zero_instance_count` | `int` | Instances with all finite evaluated entries `<= zero_threshold`. |
| `instances_with_zero_attributions_count` | `int` | Assessable instances with at least one finite evaluated entry `<= zero_threshold`. |
| `empty_evaluation_instances_count` | `int` | Instances with `0` evaluated features (`evaluated_mask` all `False`). |
| `per_instance_fcr` | `List[Optional[float]]` | Per-instance finite ratio (`None` if empty evaluation mask on that instance). |
| `per_instance_gini` | `List[Optional[float]]` | Per-instance Gini (`None` if no finite evaluated entries on that instance). |
| `per_instance_evaluated_count` | `List[int]` | Number of evaluated entries per instance. |

### `score` and `metadata`

- `report.score`: Always `None`.
- `report.metadata`: Copy of `batch.metadata` updated with any user-supplied `metadata`.

---

## Interpreting Findings & Caveats

| Condition | Finding Title | Severity |
| --- | --- | --- |
| `nan_count > 0` | `"NaN Values Detected in Evaluated Attributions"` | `CRITICAL` |
| `inf_count > 0` | `"Infinite Values Detected in Evaluated Attributions"` | `CRITICAL` |
| `fcr < 1.0` when `nan_count == 0` and `inf_count == 0` | `"Incomplete Feature Coverage Ratio"` | `HIGH` |
| `degenerate_instance_count > 0` | `"Degenerate Attribution Vectors Identified"` | `HIGH` |
| `empty_evaluation_instances_count > 0` | `"Instances With Zero Evaluated Features"` | `INFO` |
| Partial zeros (`instances_with_zero_attributions_count > 0` and `all_zero_instance_count == 0`) | `"Zero Attribution Features Observed"` | `INFO` |
| `gini_coefficient is not None` | `"Attribution Concentration (Gini Coefficient)"` | `INFO` |

```{important}
**Gini concentration is a measure of sparsity, not explanation correctness or fidelity.**

A high Gini score (near `1.0`) simply means attribution magnitude is concentrated in a few features. That is desirable when a model truly depends on one or two drivers, and undesirable if the explainer collapsed onto an irrelevant feature. Conversely, a low Gini score (near `0.0`) simply indicates uniform magnitude across evaluated features—or an all-zero degenerate vector, which yields `gini = 0.0`—and says nothing on its own about whether the attributions reflect the model.
```

---

## Conditions Producing Missing or Unassessed Results

- `report.is_assessed` is `False` (and `feature_coverage_ratio`, `gini_coefficient`, and `degeneracy_rate` are all `None`) **only** when `total_evaluated_entries == 0` (every entry in `batch.evaluated_mask` is `False`).
- `gini_coefficient` is `None` (even when `is_assessed == True`) if every evaluated entry in the batch is `NaN` or `Inf`, because no instance has a finite evaluated value.
- Any `NaN`, `Inf`, or `0.0` located at `evaluated_mask[i, j] == False` is intentionally ignored and does not trigger `CRITICAL` or `HIGH` findings.

---

## Runnable Example

```python
import numpy as np
from xai_auditor import ExplanationBatch, audit_coverage

values = np.array([
    [0.65, -0.25, 0.08, 0.02],   # normal attributions
    [0.0, 0.0, 0.0, 0.0],        # degenerate all-zero vector
    [0.40, np.nan, -0.10, 0.05], # corrupted NaN on evaluated entry
    [0.0, 0.0, np.inf, 0.0],     # inf at an UNEVALUATED sparse position (masked False)
])

# Row 3 has only features 0 and 1 evaluated (mask=True); features 2 and 3 are unevaluated (mask=False)
eval_mask = np.array([
    [True, True, True, True],
    [True, True, True, True],
    [True, True, True, True],
    [True, True, False, False],
])

batch = ExplanationBatch(
    values=values,
    feature_names=["age", "income", "utilization", "tenure"],
    explainer_name="demo",
    evaluated_mask=eval_mask,
)

report = audit_coverage(batch)

print("Assessed:", report.is_assessed)
print("Score:", report.score)
print("Total evaluated:", report.metrics["total_evaluated_entries"])
print("Finite evaluated:", report.metrics["finite_evaluated_entries"])
print("FCR:", round(report.metrics["feature_coverage_ratio"], 4))
print("NaN count:", report.metrics["nan_count"], "| Inf count:", report.metrics["inf_count"])
print("Degenerate instances:", report.metrics["degenerate_instance_count"])
print("Degeneracy rate:", report.metrics["degeneracy_rate"])
print("Mean Gini:", round(report.metrics["gini_coefficient"], 4))
for f in report.findings:
    print(f"[{f.severity.value}] {f.title}")
```

Observed output:

```text
Assessed: True
Score: None
Total evaluated: 14
Finite evaluated: 13
FCR: 0.9286
NaN count: 1 | Inf count: 0
Degenerate instances: 2
Degeneracy rate: 0.5
Mean Gini: 0.2348
[CRITICAL] NaN Values Detected in Evaluated Attributions
[HIGH] Degenerate Attribution Vectors Identified
[INFO] Attribution Concentration (Gini Coefficient)
```

Notice two important behaviors in that output:

1. Row 3's `np.inf` was masked out (`evaluated_mask[3, 2] == False`), so `inf_count == 0`—while its two evaluated entries `[0.0, 0.0]` caused Row 3 to join Row 1 as a degenerate all-zero vector (`degenerate_instance_count == 2`, `degeneracy_rate == 0.5`).
2. `Mean Gini` averages `[0.515, 0.0, 0.4242..., 0.0]` across the four instances that had at least one finite evaluated entry (ignoring Row 2's `NaN` when computing Row 2's 3-feature Gini).

---

## Limitations & Recommended Use Cases

- **Recommended use cases**: Run `audit_coverage` first as an automated integrity gate in batch pipelines or the CLI (`xai-auditor run --batch ... --audits coverage`) before running downstream perturbation or drift audits.
- **Limitations**:
  - Does not inspect model predictions, input features, or attribution signs (`+` vs `-`).
  - Cannot tell whether a sparse high-Gini explanation focused on the *right* features or merely collapsed onto noisy ones.
  - Because `gini_coefficient` treats `[0, 0, ..., 0]` and `[c, c, ..., c]` identically (`0.0`), always read `gini_coefficient` alongside `degeneracy_rate`.
