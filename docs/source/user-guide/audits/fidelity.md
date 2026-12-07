# Fidelity (`audit_fidelity`)

## Purpose

{func}`~xai_auditor.audit_fidelity` evaluates **attribution faithfulness to the trained model** by progressively removing (deletion) and restoring (insertion) each instance's top-attributed features using empirical background marginals, and checking whether prediction changes match the direction implied by each attribution's sign.

It answers:

- **Do removing the highest-magnitude features and restoring them into an empirical baseline move the model's target prediction (`aopc_deletion`, `aopc_insertion`)?**
- **How often does deleting an individual feature move the prediction in the opposite direction from its attribution sign (`soft_monotonicity_violation_rate`)?**

Fidelity tests alignment between attributions and the *trained model's input–output behavior*, not ground-truth causal mechanisms in the real world.

---

## Signature & Inputs

```python
from xai_auditor import audit_fidelity

audit_fidelity(
    batch,
    model,
    background_data,
    k_steps=10,
    samples_per_step=20,
    target_class=None,
    evaluation_data=None,
    random_state=42,
    metadata=None,
    **kwargs,
) -> AuditReport
```

See also the API reference: {func}`xai_auditor.audit_fidelity`.

### Parameters

| Parameter | Type | Default | Description |
| --- | --- | --- | --- |
| `batch` | `ExplanationBatch` | *Required* | Baseline explanations for `evaluation_data`. All evaluated entries must be finite. |
| `model` | `Any` | *Required* | Live callable `model(X)`, or an object exposing `.predict_proba(X)` or `.predict(X)`. If an object is directly callable, `callable(model)` takes priority over `.predict_proba`/`.predict`. Must return continuous regression values or class probabilities (discrete integer class predictions are rejected). |
| `background_data` | `Any` | *Required* | Non-empty 2D empirical reference array or `pandas.DataFrame` (`>= 1` row) used to draw marginal feature replacements. |
| `k_steps` | `int` | `10` | Maximum number of top-importance evaluated features perturbed per instance (`>= 1`, booleans rejected). Capped per instance at the number of evaluated features on that row. |
| `samples_per_step` | `int` | `20` | Number of empirical background rows sampled per instance (`>= 1`, booleans rejected). Capped at `len(background_data)` (`sample_size = min(samples_per_step, n_bg_samples)`), sampled without replacement. |
| `target_class` | `Optional[int]` | `None` | Non-negative class index for multiclass probability outputs. Defaults to `batch.target_class` if set. For `(n, 2)` binary outputs, defaults to class `1` when `None`; for `(n, >2)` multiclass outputs, explicit `target_class` is **mandatory**. |
| `evaluation_data` | `Optional[Any]` | `None` | 2D array or `pandas.DataFrame` of instances corresponding row-for-row to `batch`. If `None`, searches `kwargs` (`X_eval`, `X`, `data`) and then `batch.metadata` (`data`, `X`, `evaluation_data`, `instances`). |
| `random_state` | `Optional[Union[int, np.random.RandomState]]` | `42` | Integer seed, `np.random.RandomState`, or `None` for background row sampling. |
| `metadata` | `Optional[Dict[str, Any]]` | `None` | Optional extra metadata; canonical keys (`k_steps`, `samples_per_step`, `target_class`, `random_state`) cannot be overwritten. |
| `**kwargs` | `Any` | — | Backward-compatibility aliases (`X_eval`, `X`, `data`) resolved when `evaluation_data=None`. |

### Raises

- {exc}`~xai_auditor.ValidationError`: If `batch`, `model`, `k_steps`, `samples_per_step`, or `target_class` is invalid, `evaluation_data` cannot be resolved, `background_data` is empty, `target_class` conflicts with `batch.target_class`, `target_class` is missing for a `>2`-class model, DataFrame columns do not match `batch.feature_names`, or `model` returns discrete integers or unsupported types.
- {exc}`~xai_auditor.ShapeMismatchError`: If `evaluation_data` rows/columns or `background_data` columns do not match `batch`, `target_class` is out of bounds, or model prediction counts/dimensions are invalid.
- {exc}`~xai_auditor.NumericalIntegrityError`: If any evaluated entry in `batch.values` or any returned model prediction contains `NaN` or `Inf`.

---

## Methodology & Implemented Metrics

### 1. Feature Ordering & Marginal Background Sampling

For each instance `i` and input row `x_row`:

1. Identify evaluated feature indices where `evaluated_mask[i, j] == True` (all `n_features` if dense).
2. If zero features are evaluated on instance `i`, record `i` in `empty_evaluation_instances_count` and exclude it from perturbation metrics.
3. Sort evaluated indices descending by `|batch.values[i, j]|`, breaking ties deterministically ascending by `batch.feature_names[j]`. Set `inst_steps = min(k_steps, len(evaluated_indices))`.
4. Draw `sample_size = min(samples_per_step, n_bg_samples)` background rows `bg_sample` from `background_data` without replacement (`replace=False`). Mixed integer/float NumPy arrays are promoted to a common dtype so floating-point replacements are never truncated.

### 2. Deletion Perturbation & AOPC Deletion

1. Compute baseline prediction `orig_pred = f_target(x_row)` and initialize `del_batch` as `sample_size` copies of `x_row`, with `del_curve = [orig_pred]` and `prev_pred = orig_pred`.
2. For each step `s = 0..inst_steps - 1` (feature `feat_idx = evaluated_indices[s]`):
   - Replace column `feat_idx` in `del_batch` with the corresponding column from `bg_sample`. All earlier `0..s-1` columns remain replaced as well (cumulative marginal deletion).
   - Evaluate the model on `del_batch` and take `step_mean = mean(f_target(del_batch))`. Append `step_mean` to `del_curve`.
   - Compute step change `delta = step_mean - prev_pred` for monotonicity checking (see below), then set `prev_pred = step_mean`.
3. Per-instance deletion AOPC is `mean(orig_pred - del_curve[1:])`, and `aopc_deletion` is the mean across all assessable instances.

### 3. Insertion Perturbation & AOPC Insertion

1. Initialize `ins_batch = bg_sample.copy()` and compute `bg_baseline = mean(f_target(ins_batch))`, with `ins_curve = [bg_baseline]`.
2. For each step `s = 0..inst_steps - 1`:
   - Set column `feat_idx = evaluated_indices[s]` across every row of `ins_batch` to `x_row`'s feature value (cumulative restoration).
   - Compute `step_mean = mean(f_target(ins_batch))` and append to `ins_curve`.
3. Per-instance insertion AOPC is `mean(ins_curve[1:] - bg_baseline)`, and `aopc_insertion` is the mean across all assessable instances.

### 4. Soft Monotonicity Violation Rate

During each deletion step `s` with attribution `attr_val = batch.values[i, feat_idx]` and `delta = step_mean - prev_pred`, using numerical tolerance `tol = 1e-5`:

- If `attr_val > 1e-7` (positive contributor): increments `total_directional_checks`; counts a violation if `delta > 1e-5` (removing a positive driver increased the target prediction beyond tolerance).
- If `attr_val < -1e-7` (negative suppressor): increments `total_directional_checks`; counts a violation if `delta < -1e-5` (removing a negative suppressor decreased the target prediction beyond tolerance).
- If `|attr_val| <= 1e-7` (zero attribution): increments `zero_attribution_steps_count` without imposing any directional check or violation.

`soft_monotonicity_violation_rate = total_monotonicity_violations / total_directional_checks` (`0.0` if `total_directional_checks == 0`, or `None` if `0` instances were assessable).

### Returned `metrics` Keys

| Key | Type | Meaning |
| --- | --- | --- |
| `aopc_deletion` | `Optional[float]` | Mean signed prediction drop (`orig_pred - step_mean`) across steps and assessable instances. |
| `aopc_insertion` | `Optional[float]` | Mean signed prediction recovery (`step_mean - bg_baseline`) across steps and assessable instances. |
| `soft_monotonicity_violation_rate` | `Optional[float]` | Fraction of directional deletion steps violating signed monotonicity (`tol = 1e-5`). |
| `total_directional_checks` | `int` | Count of deletion steps with `|attr_val| > 1e-7`. |
| `monotonicity_violations_count` | `int` | Count of steps exceeding directional tolerance. |
| `zero_attribution_steps_count` | `int` | Deletion steps where `|attr_val| <= 1e-7`. |
| `deletion_curve` / `insertion_curve` | `List[float]` | Step-by-step mean prediction trajectories from step `0` through `k_steps` executed. |
| `k_steps` / `requested_k_steps` | `int` / `int` | Maximum executed steps across instances vs. requested `k_steps`. |
| `samples_per_step` / `requested_samples_per_step` | `int` / `int` | Effective `min(samples_per_step, background_sample_count)` vs. requested `samples_per_step`. |
| `target_class` | `Optional[int]` | Resolved target class index, or `None` for 1D regression/single-output models. |
| `n_instances` / `assessable_instance_count` | `int` / `int` | Total vs. assessable instances (`>= 1` evaluated feature). |
| `empty_evaluation_instances_count` | `int` | Instances excluded due to having `0` evaluated features. |
| `n_features` / `background_sample_count` | `int` / `int` | Feature count and total rows in `background_data`. |

### `score` and `metadata`

- `report.score`: Always `None`.
- `report.metadata`: Preserves canonical `"k_steps"` (executed), `"samples_per_step"` (effective), `"target_class"`, and `"random_state"` alongside any user-supplied `metadata`.

---

## Interpreting Findings & Caveats

| Condition | Finding Title | Severity |
| --- | --- | --- |
| `is_assessed` | `"AOPC Deletion Evaluated"` | `INFO` |
| `is_assessed` | `"AOPC Insertion Evaluated"` | `INFO` |
| `is_assessed` | `"Soft Monotonicity Violation Rate Evaluated"` | `INFO` if rate `<= 0.15`, else `MEDIUM` |
| `empty_evaluation_instances_count > 0` (when assessed) | `"Instances With Zero Evaluated Features Excluded"` | `INFO` |
| Not `is_assessed` (all instances had 0 evaluated features) | `"Fidelity Unassessed: No Evaluated Features"` | `INFO` |
| `target_class is not None` | `"Target Class Specified"` | `INFO` |

```{warning}
**Critical Interpretation Caveats**

1. **Signed AOPC can be negative and can cancel across steps or instances.**
   Because `aopc_deletion` measures the *signed* drop `f(x) - f(x_del)` and `aopc_insertion` measures the *signed* recovery `f(x_ins) - f(bg)`, **negative AOPC values are not automatic proof of an unfaithful explainer**. For example:
   - An instance dominated by negative suppressors (features pushing `f(x)` *below* the background average) experiences `f(x_del) > f(x)` when those suppressors are removed, making `orig_pred - step_mean` negative even for an exact linear additive attribution.
   - Across an evaluation batch containing both high-prediction and low-prediction instances relative to the background mean, positive and negative drops can partially cancel when averaged into a single batch AOPC. Always inspect `deletion_curve`, `insertion_curve`, and `soft_monotonicity_violation_rate` alongside AOPC.
2. **The `0.15` Soft Monotonicity severity threshold is a fixed heuristic.**
   The boundary between `INFO` (`<= 0.15`) and `MEDIUM` (`> 0.15`) is not calibrated per model family or dataset. Strong feature interactions, non-monotonic decision surfaces, probability saturation near `0` or `1`, or noisy estimators can produce non-zero directional reversals even for theoretically sound explainers.
3. **Marginal replacement breaks feature correlations.**
   Replacing columns independently from `background_data` evaluates the model under a marginal (interventional) distribution. When features are strongly correlated, out-of-distribution combinations can cause model predictions to fluctuate in ways the model never encounters on real inputs.
```

---

## Conditions Producing Missing or Unassessed Results

- `report.is_assessed` is `False`—and `aopc_deletion`, `aopc_insertion`, and `soft_monotonicity_violation_rate` are `None`, with empty `deletion_curve` / `insertion_curve`—when every instance in `batch.evaluated_mask` has zero evaluated features.
- When only some instances have empty `evaluated_mask` rows, those rows are excluded and noted in an `INFO` finding (`empty_evaluation_instances_count`).
- If every evaluated attribution has `|a| <= 1e-7`, `total_directional_checks == 0` and `soft_monotonicity_violation_rate` returns `0.0` (not `None`) when at least one instance is assessable.

---

## Runnable Example

The script below demonstrates both a faithful linear-model attribution (`soft_monotonicity_violation_rate == 0.0`) and how negative suppressors/cross-instance cancellation behave under signed AOPC:

```python
import numpy as np
from xai_auditor import ExplanationBatch, audit_fidelity

rng = np.random.default_rng(42)
weights = np.array([3.0, -2.0, 0.5, 0.0])

def linear_model(X):
    return np.asarray(X, dtype=float) @ weights

X_bg = rng.normal(0.0, 1.0, size=(50, 4))
X_eval = np.array([
    [1.8, -1.2, 0.4, 0.5],   # high positive prediction -> positive deletion drop
    [-1.5, 1.4, -0.3, -0.2], # negative prediction -> negative deletion drop (prediction rises toward bg mean)
    [1.0, -0.5, 0.2, 0.1],
])

# Exact interventional attributions relative to background mean: w * (x - mean(X_bg))
bg_mean = np.mean(X_bg, axis=0)
exact_attr = weights * (X_eval - bg_mean)
# Deliberately reversed attributions for comparison
reversed_attr = -exact_attr

features = ["f0", "f1", "f2", "f3"]

exact_batch = ExplanationBatch(exact_attr, feature_names=features, explainer_name="exact_shap")
bad_batch = ExplanationBatch(reversed_attr, feature_names=features, explainer_name="inverted")

rep_exact = audit_fidelity(exact_batch, linear_model, X_bg, evaluation_data=X_eval, k_steps=4, samples_per_step=50, random_state=42)
rep_bad = audit_fidelity(bad_batch, linear_model, X_bg, evaluation_data=X_eval, k_steps=4, samples_per_step=50, random_state=42)

print("Exact   | assessed:", rep_exact.is_assessed, "| del AOPC:", round(rep_exact.metrics["aopc_deletion"], 4),
      "| ins AOPC:", round(rep_exact.metrics["aopc_insertion"], 4),
      "| mono viol:", rep_exact.metrics["soft_monotonicity_violation_rate"],
      "| score:", rep_exact.score)
print("Inverted| assessed:", rep_bad.is_assessed, "| del AOPC:", round(rep_bad.metrics["aopc_deletion"], 4),
      "| ins AOPC:", round(rep_bad.metrics["aopc_insertion"], 4),
      "| mono viol:", rep_bad.metrics["soft_monotonicity_violation_rate"],
      "| score:", rep_bad.score)
```

Observed output:

```text
Exact   | assessed: True | del AOPC: 1.6831 | ins AOPC: 1.6831 | mono viol: 0.0 | score: None
Inverted| assessed: True | del AOPC: 1.6831 | ins AOPC: 1.6831 | mono viol: 1.0 | score: None
```

Look closely at what that comparison reveals: because `|reversed_attr| == |exact_attr|`, both batches remove and insert features in the **exact same magnitude order** (producing identical AOPC values), yet `soft_monotonicity_violation_rate` separates them (`0.0` vs `1.0`) because inverted signs systematically violate every directional prediction check!

---

## Limitations & Recommended Use Cases

- **Recommended use cases**: Comparing competing explainers (e.g., SHAP vs. LIME vs. random/baseline attributions) on the *same model, instances, and background data*, checking whether signed directions match model behavior (`soft_monotonicity_violation_rate`), and inspecting full `deletion_curve` / `insertion_curve` trajectories.
- **Limitations**:
  - Marginal background replacement ignores feature dependencies and can probe impossible combinations on strongly correlated tabular data.
  - Signed AOPC can mask instance-level directional cancellations; always check `soft_monotonicity_violation_rate` and curves together.
  - Because `k_steps` orders features by `|a|`, comparing two explainers that only differ in global sign requires checking `soft_monotonicity_violation_rate`, not AOPC alone.
