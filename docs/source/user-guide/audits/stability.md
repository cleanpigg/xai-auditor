# Stability (`audit_stability`)

## Purpose

{func}`~xai_auditor.audit_stability` measures **local explanation sensitivity to small input perturbations** (Empirical Local Lipschitz Sensitivity) and **run-to-run explainer stochasticity** on unchanged inputs (Sampling Variance).

It answers:

- **How sharply do attributions shift when evaluation inputs receive small empirical-scale perturbations (`empirical_local_lipschitz_mean`, `empirical_local_lipschitz_max`)?**
- **Does the explainer itself return identical attributions across repeated calls on the exact same input (`sampling_variance_mean`, `is_deterministic_explainer`)?**

Stability evaluates smoothness and repeatability of the explanation generator, **not whether the explanations accurately reflect the model** (a constant dummy explainer returning `[1, 0, 0]` for every input has zero Lipschitz sensitivity and zero sampling variance, yet zero fidelity).

---

## Signature & Inputs

```python
from xai_auditor import audit_stability

audit_stability(
    batch,
    model,
    explainer,
    background_data,
    perturbation_radius=0.02,
    n_perturbations=10,
    n_runs=5,
    random_state=None,
    evaluation_data=None,
    target_class=None,
    categorical_features=None,
    metadata=None,
    **kwargs,
) -> AuditReport
```

See also the API reference: {func}`xai_auditor.audit_stability`.

### Parameters

| Parameter | Type | Default | Description |
| --- | --- | --- | --- |
| `batch` | `ExplanationBatch` | *Required* | Baseline explanations evaluated on `evaluation_data`. All evaluated entries must be finite (`NaN`/`Inf` raises {exc}`~xai_auditor.NumericalIntegrityError`). Provides the baseline attributions compared against perturbed runs. |
| `model` | `Any` | *Required (arg)* | Trained model or prediction function. Required when `explainer` is a LIME explainer exposing `.explain_instance`; may be `None` for callable or `.shap_values` explainers. |
| `explainer` | `Any` | *Required* | Callable `explainer(X)` (returning an `ExplanationBatch`, `shap.Explanation`, 2D/3D NumPy array, or legacy list of 2D arrays), object exposing `.shap_values(X)`, or LIME explainer exposing `.explain_instance`. |
| `background_data` | `Any` | *Required* | Empirical 2D array or `pandas.DataFrame` (`>= 1` row) used to compute feature scales (`std`, `min`, `max`), auto-detect categorical features, and estimate empirical category frequencies. Numerical background columns must be finite. |
| `perturbation_radius` | `float` | `0.02` | Positive finite scale factor (`> 0`). Numerical features receive Gaussian jitter `N(0, perturbation_radius * std_j)`; categorical features resample from empirical category frequencies with probability `min(1.0, perturbation_radius * 5.0)`. |
| `n_perturbations` | `int` | `10` | Positive integer (`>= 1`) number of perturbed neighbors generated per instance. |
| `n_runs` | `int` | `5` | Positive integer (`>= 1`) repeated explainer calls per unchanged instance for sampling variance. Setting `n_runs=1` disables sampling variance (`None`). |
| `random_state` | `Optional[Union[int, np.random.RandomState]]` | `None` | Optional seed or `RandomState` for perturbation generation. **Defaults to `None` (unseeded)**—pass an explicit integer seed for reproducible stability audits. |
| `evaluation_data` | `Optional[Any]` | `None` | 2D array or `pandas.DataFrame` matching `batch`. Falls back to `kwargs` (`X_eval`, `X`, `data`) or `batch.metadata` (`data`, `X`, `evaluation_data`, `instances`). |
| `target_class` | `Optional[int]` | `None` | Non-negative class index for multiclass outputs (`batch.target_class` used if `None`; conflicts raise {exc}`~xai_auditor.ValidationError`). |
| `categorical_features` | `Optional[Sequence[Union[int, str]]]` | `None` | Explicit 0-based feature indices or feature names to treat as categorical. When `None`, auto-detected from `background_data`. |
| `metadata` | `Optional[Dict[str, Any]]` | `None` | Optional extra metadata; canonical keys (`perturbation_radius`, `n_perturbations`, `n_runs`, `target_class`, `random_state`) cannot be overwritten. |
| `**kwargs` | `Any` | — | Backward-compatibility aliases (`X_eval`, `X`, `data`). |

### Raises

- {exc}`~xai_auditor.ValidationError`: If `batch`, `explainer`, parameters, `categorical_features`, `target_class`, or DataFrame columns are invalid, or if a LIME explainer is given without a usable `model`.
- {exc}`~xai_auditor.ShapeMismatchError`: If `evaluation_data`, `background_data`, or explainer output shapes fail to match `batch`.
- {exc}`~xai_auditor.NumericalIntegrityError`: If baseline evaluated attributions, numerical `background_data` columns, or explainer-returned evaluated attributions contain `NaN` or `Inf`.

---

## Methodology & Implemented Metrics

### 1. Categorical Detection & Empirical Background Statistics

- **Auto-detection (when `categorical_features=None`)**: A column in `background_data` is classified as categorical if it has non-numeric dtype, **or** if it is numeric with `1` to `4` finite integer-valued unique entries (`np.mod(uniques, 1) == 0`) and (for floating-point columns) fewer unique values than non-null entries (`len(uniques) < len(non_null)`). Override this with explicit `categorical_features` if you have integer-coded ordinal features with `<= 4` levels or categorical features with `>= 5` levels.
- For each numerical column `j`, `audit_stability` computes population standard deviation `feat_stds[j] = np.std(col, ddof=0)`, `feat_mins[j]`, and `feat_maxs[j]` across `background_data`. For each categorical column, it records unique categories and empirical relative frequencies.

### 2. Part A: Explainer Sampling Variance (`n_runs >= 2`)

For each instance `i` in `evaluation_data`:

1. Invoke `_invoke_explainer(x_row)` `n_runs` times on the **unchanged** row `x_row`.
2. For each feature `j`, collect every observation where that run evaluated feature `j` (`evaluated_mask` is `True` or `None`).
3. If `obs_count >= 2`, compute sample variance (`np.var(..., ddof=1)`). If `obs_count < 2` (for instance, a sparse LIME run did not select feature `j` at least twice), record `None`.
4. Average valid feature variances per instance (`per_instance_sampling_variance[i]`), then compute global `sampling_variance_mean` and `sampling_variance_max` across instances.
5. Classify `is_deterministic_explainer = bool(sampling_variance_mean < 1e-10)`.

When `n_runs == 1`, `sampling_variance_mean`, `sampling_variance_max`, and `is_deterministic_explainer` are all `None`.

### 3. Part B: Empirical Local Lipschitz Sensitivity

For each instance `i` and perturbation `1..n_perturbations`:

1. **Generate perturbed row `x_pert`**:
   - Numerical feature `j` with `feat_stds[j] > 1e-12`: add `N(0, perturbation_radius * feat_stds[j])` and clip independently to `[feat_mins[j], feat_maxs[j]]`. Near-constant features (`feat_stds[j] <= 1e-12`) are left unchanged.
   - Categorical feature `j` with `> 1` category: with probability `min(1.0, perturbation_radius * 5.0)`, draw a category from the empirical background distribution `cat_distributions[j]`.
2. **Compute normalized input distance `d_x`**:
   - Numerical coordinates contribute `((x_pert[j] - x_orig[j]) / scale_j)^2` (using `scale_j = feat_stds[j]` if `> 1e-12`, else `1.0`).
   - Categorical coordinates contribute `1.0` if `x_pert[j] != x_orig[j]`, else `0.0`.
   - `d_x = sqrt(sum_squared_numeric + categorical_mismatch_count)`.
3. **Compute attribution shift `d_a` and Lipschitz ratio**:
   - Invoke `_invoke_explainer(x_pert)` and compare against the baseline attribution `batch.values[i]`.
   - Restrict comparison to **commonly evaluated features** `common_mask = orig_mask & pert_mask`. If `common_mask` is all `False`, increment `unassessable_comparisons_count` and record `None`.
   - Otherwise `d_a = ||pert_attr[common_mask] - orig_attr[common_mask]||_2`.
   - If `d_x > 1e-12`: ratio is `d_a / d_x`.
   - If `d_x <= 1e-12` (zero-distance perturbation):
     - If `d_a <= 1e-12` (`0/0` indeterminate): increment `zero_distance_zero_shift_count` and record `None` rather than inventing `0.0`.
     - If `d_a > 1e-12` (stochastic explainer changed output on identical input): increment `zero_distance_nonzero_shift_count` and record `math.inf`.

### Returned `metrics` Keys

| Key | Type | Meaning |
| --- | --- | --- |
| `empirical_local_lipschitz_mean` | `Optional[float]` | Mean valid Lipschitz ratio (`d_a / d_x`) across all perturbations and instances (can be `inf` or `None`). |
| `empirical_local_lipschitz_max` | `Optional[float]` | Maximum observed valid Lipschitz ratio across all perturbations and instances. |
| `sampling_variance_mean` / `sampling_variance_max` | `Optional[float]` | Global mean and max per-instance sample variance across unchanged repeats (`None` if `n_runs=1` or `< 2` valid repeats per feature). |
| `is_deterministic_explainer` | `Optional[bool]` | `True` when `sampling_variance_mean < 1e-10`, `False` otherwise, `None` when sampling variance unavailable. |
| `per_instance_lipschitz` / `per_instance_lipschitz_max` | `List[Optional[float]]` | Per-instance mean and max valid Lipschitz ratios. |
| `per_instance_lipschitz_observations` | `List[List[Optional[float]]]` | Full matrix of per-perturbation ratios (including `None` for excluded `0/0` or disjoint masks, and `inf` for `nonzero/0`). |
| `per_instance_sampling_variance` | `List[Optional[float]]` | Per-instance mean feature sampling variance. |
| `per_instance_feature_sampling_variance` | `List[Dict[str, Optional[float]]]` | Per-instance, per-feature sample variance map. |
| `sampling_variance_observation_counts` | `List[Dict[str, int]]` | Per-instance, per-feature evaluated repeat counts. |
| `perturbation_radius` / `n_perturbations` / `n_runs` | `float` / `int` / `int` | Configured stability parameters. |
| `n_instances` / `n_features` | `int` / `int` | Batch row and column counts. |
| `zero_distance_perturbations_count` | `int` | Perturbations with `d_x <= 1e-12`. |
| `zero_distance_zero_shift_count` / `zero_distance_nonzero_shift_count` | `int` / `int` | Breakdown of zero-distance perturbations into `0/0` excluded (`None`) vs. `nonzero/0` (`inf`). |
| `unassessable_comparisons_count` | `int` | Perturbations where `orig_mask & pert_mask` had zero common features. |
| `valid_lipschitz_observations_count` | `int` | Count of numeric (including `inf`) Lipschitz observations included in mean/max. |
| `target_class` | `Optional[int]` | Effective target class index. |

### `score` and `metadata`

- `report.score`: Always `None`.
- `report.metadata`: Preserves `"perturbation_radius"`, `"n_perturbations"`, `"n_runs"`, `"target_class"`, and `"random_state"`.

---

## Interpreting Findings & Caveats

| Condition | Finding Title | Severity |
| --- | --- | --- |
| `empirical_local_lipschitz_mean is None` | `"Empirical Local Lipschitz Sensitivity Unavailable"` | `INFO` |
| `isinf(empirical_local_lipschitz_mean)` | `"Non-Finite Local Lipschitz Sensitivity Detected"` | `HIGH` |
| Finite Lipschitz ratio | `"Empirical Local Lipschitz Sensitivity Evaluated"` | `INFO` if `mean <= 1.0`, else `MEDIUM` |
| `sampling_variance_mean is None` | `"Explainer Sampling Variance Unavailable"` | `INFO` |
| `sampling_variance_mean is not None` | `"Explainer Sampling Variance Evaluated"` | `INFO` if `is_deterministic_explainer`, else `MEDIUM` |
| `zero_distance_perturbations_count > 0` | `"Zero-Distance Perturbations Encountered"` | `MEDIUM` if `zero_distance_nonzero_shift_count > 0`, else `INFO` |
| `unassessable_comparisons_count > 0` | `"Unassessable Sparse Attribution Comparisons"` | `INFO` |

```{important}
**Critical Interpretation & Methodological Caveats**

1. **Local Lipschitz ratios are scale-sensitive (not baseline-normalized).**
   `d_a = ||a' - a||_2` is an unnormalized L2 attribution shift, whereas `d_x` is standardized by background feature standard deviations. Consequently, if Model A predicts in log-odds (`[-5, 5]`) and Model B predicts probabilities (`[0, 1]`), Model A's attributions and Lipschitz ratios will naturally be roughly an order of magnitude larger even if relative stability is identical. Compare `empirical_local_lipschitz_mean` across models only on compatible output/attribution scales (the `<= 1.0` `INFO` vs `MEDIUM` boundary is uncalibrated across scales).
2. **Coordinate-wise clipping `[feat_mins, feat_maxs]` does not preserve feature correlations.**
   Perturbing each numerical feature independently and clamping to empirical column bounds ensures marginals stay inside observed box ranges, not the joint data manifold. Correlated features may visit unrealistic joint combinations.
3. **`random_state` defaults to `None`.**
   Unlike `audit_fidelity` and `audit_manipulation` (which default to `random_state=42`), `audit_stability` defaults to `random_state=None`. Pass an explicit integer seed when repeatability across CI runs or model comparisons is required.
4. **Baseline consistency matters.**
   Part B compares each perturbed explanation against `batch.values[i]`. Always make sure `batch` was generated by the same `explainer`, `model`, `target_class`, and `evaluation_data` you pass to `audit_stability`.
```

---

## Conditions Producing Missing or Unassessed Results

- `empirical_local_lipschitz_mean` and `empirical_local_lipschitz_max` are `None` if every perturbation had either `0` common evaluated features (`unassessable_comparisons_count`) or `d_x <= 1e-12` with `d_a <= 1e-12` (`zero_distance_zero_shift_count`).
- `sampling_variance_mean`, `sampling_variance_max`, and `is_deterministic_explainer` are `None` when `n_runs == 1`, or when no feature on any instance was evaluated at least twice across repeated runs.
- `report.is_assessed` is `False` only when **both** `empirical_local_lipschitz_mean is None` **and** `sampling_variance_mean is None`.

---

## Runnable Example

```python
import numpy as np
from xai_auditor import ExplanationBatch, audit_stability

rng = np.random.default_rng(42)
X_bg = rng.normal(0.0, 1.0, size=(80, 4))
X_eval = np.array([
    [0.8, -0.5, 0.3, 0.0],
    [-0.4, 1.1, -0.2, 1.0],
    [0.2, 0.1, 0.9, 0.0],
])
# Make column 3 binary categorical {0, 1} so auto-detection and mixed perturbation run cleanly
X_bg[:, 3] = rng.integers(0, 2, size=80)

features = ["f0", "f1", "f2", "is_active"]

# Linear gradient explainer: exact deterministic attributions proportional to input weights
def deterministic_explainer(X):
    X_arr = np.asarray(X, dtype=float)
    w = np.array([1.2, -0.8, 0.5, 0.3])
    return X_arr * w

base_batch = ExplanationBatch(
    values=deterministic_explainer(X_eval),
    feature_names=features,
    explainer_name="linear_grad",
)

report = audit_stability(
    batch=base_batch,
    model=None,
    explainer=deterministic_explainer,
    background_data=X_bg,
    evaluation_data=X_eval,
    perturbation_radius=0.02,
    n_perturbations=10,
    n_runs=5,
    random_state=42,
)

print("Assessed:", report.is_assessed)
print("Score:", report.score)
print("Lipschitz mean:", round(report.metrics["empirical_local_lipschitz_mean"], 4))
print("Lipschitz max:", round(report.metrics["empirical_local_lipschitz_max"], 4))
print("Sampling variance mean:", report.metrics["sampling_variance_mean"])
print("Deterministic:", report.metrics["is_deterministic_explainer"])
for f in report.findings:
    print(f"[{f.severity.value}] {f.title}")
```

Observed output:

```text
Assessed: True
Score: None
Lipschitz mean: 0.8465
Lipschitz max: 1.1475
Sampling variance mean: 0.0
Deterministic: True
[INFO] Empirical Local Lipschitz Sensitivity Evaluated
[INFO] Explainer Sampling Variance Evaluated
```

---

## Limitations & Recommended Use Cases

- **Recommended use cases**: Detecting stochastic instability in Monte Carlo/sampling-based explainers (LIME, KernelSHAP with low `nsamples`), verifying determinism (`n_runs >= 2`), and identifying hypersensitive local regions around decision boundaries.
- **Limitations**:
  - Empirical local Lipschitz ratios depend on attribution output scale and are not invariant to uniform rescaling of attribution units.
  - Box clipping ignores inter-feature correlations.
  - Low sensitivity does not guarantee faithfulness (pair with {doc}`fidelity`).
