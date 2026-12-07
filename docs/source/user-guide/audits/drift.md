# Distributional Drift (`audit_drift`)

## Purpose

{func}`~xai_auditor.audit_drift` compares a **reference** {class}`~xai_auditor.ExplanationBatch` against a **comparison** {class}`~xai_auditor.ExplanationBatch` to quantify whether attribution distributions and global feature-importance rankings have shifted over time, across cohorts, or across model versions.

It answers:

- **Have per-feature attribution distributions shifted (`mean_psi`, `mean_wasserstein_1d`, `mean_standardized_wasserstein`)?**
- **Has the joint multivariate attribution distribution shifted (`multivariate_energy_distance`)?**
- **Has the global ranking of mean `|attribution|` across features changed (`importance_ranking_spearman`, `top_importance_feature_changed`)?**

Drift detects changes in *explanation distributions*, not whether the underlying model predictions improved, degraded, or remained well calibrated.

---

## Signature & Inputs

```python
from xai_auditor import audit_drift

audit_drift(
    reference_batch,
    comparison_batch,
    n_bins=10,
    eps=1e-4,
    min_samples=2,
    zero_threshold=1e-12,
    metadata=None,
) -> AuditReport
```

See also the API reference: {func}`xai_auditor.audit_drift`.

### Parameters

| Parameter | Type | Default | Description |
| --- | --- | --- | --- |
| `reference_batch` | `ExplanationBatch` | *Required* | Baseline `ExplanationBatch` (for example, validation or training-window explanations). |
| `comparison_batch` | `ExplanationBatch` | *Required* | Current `ExplanationBatch` to compare against `reference_batch`. Must have the exact same feature count and canonical set of `feature_names` (column order may differ and is realigned automatically to match `reference_batch`). |
| `n_bins` | `int` | `10` | Target number of reference-anchored quantile bins for PSI (`>= 2`, booleans rejected). |
| `eps` | `float` | `1e-4` | Positive smoothing floor strictly in `(0.0, 0.5)` applied to PSI bin proportions prior to renormalization. |
| `min_samples` | `int` | `2` | Minimum number of finite evaluated observations required per feature in **both** batches to evaluate drift (`>= 2`, booleans rejected). |
| `zero_threshold` | `float` | `1e-12` | Non-negative finite tolerance (`>= 0.0`) below which reference spread (`std` or range) or distributional shifts are treated as zero. |
| `metadata` | `Optional[Dict[str, Any]]` | `None` | Optional extra metadata; canonical keys (`n_bins`, `eps`, `min_samples`, `zero_threshold`, `target_class`, `features_realigned`, `composite_scoring`) cannot be overwritten. |

### Raises

- {exc}`~xai_auditor.ValidationError`: If either batch is not an `ExplanationBatch`, hyperparameters (`n_bins`, `eps`, `min_samples`, `zero_threshold`) are invalid, feature-name sets do not match, or both batches specify conflicting non-`None` `target_class` values.
- {exc}`~xai_auditor.ShapeMismatchError`: If `reference_batch.n_features != comparison_batch.n_features`. (Instance counts `n_instances` may freely differ between reference and comparison batches.)

---

## Methodology & Implemented Metrics

### 1. Alignment & Valid Observation Filtering

- Columns in `comparison_batch` are matched by canonical feature name and reordered to `reference_batch.feature_names` if necessary (`features_realigned = True`).
- For each feature `j`, only entries that are **both evaluated** (`evaluated_mask[:, j] == True` or dense) **and finite** (`isfinite`) are retained (`ref_valid_j`, `comp_valid_j`).
- Excluded non-finite evaluated entries are counted (`reference_nonfinite_evaluated_count`, `comparison_nonfinite_evaluated_count`).
- Any feature where `len(ref_valid_j) < min_samples` or `len(comp_valid_j) < min_samples` is placed in `insufficient_data_features` with `None` metrics.

### 2. Reference-Anchored Population Stability Index (`PSI`)

For each assessable feature `j`, bin edges are constructed strictly from `ref_valid_j` using a three-tier strategy:

1. **Constant reference** (`unique <= 1` or `max - min <= zero_threshold`):
   - If every `comp_valid_j` lies within `zero_threshold` of the reference constant `c`, PSI is `0.0` (`1` effective bin).
   - Otherwise, uses exact 2-bin support `{== c, != c}`.
2. **Naturally low-cardinality reference** (`unique <= n_bins`):
   - Splits at midpoints between sorted unique reference values so every distinct reference value receives its own bin (`n_eff_bins == unique.size`). Tracked in `low_cardinality_features` when `n_ref >= n_bins`.
3. **Multi-valued reference** (`unique > n_bins`):
   - Computes `n_bins` quantile edges strictly inside `(min_r, max_r)` and deduplicates ties.
   - If ties collapse interior quantiles onto `min_r` or `max_r`, inserts the adjacent unique-value midpoint to isolate that boundary point mass.
   - **Deliberate fallback under heavy tie collapse**: If fewer than `max(1, (n_bins - 1) // 2)` interior edges survive quantile deduplication, surviving quantile edges are supplemented with evenly spaced unique-value midpoints up to `n_bins - 1` interior edges so binning does not collapse into 1–2 overly coarse bins.

Both reference and comparison empirical bin proportions `counts / n` are floored via `pct = np.maximum(eps, counts / n)` and **renormalized so `sum(pct) == 1.0`**, then combined via:

`PSI = sum((pct_comp - pct_ref) * ln(pct_comp / pct_ref))` (clamped at `>= 0.0`).

Reduced bin resolution (`n_eff_bins < n_bins`) is transparently flagged under `low_bin_resolution_features`, split into `low_sample_bin_resolution_features` (`n_ref < n_bins`) and `tied_quantile_bin_resolution_features` (`n_ref >= n_bins`, `unique > n_bins`, `n_eff < n_bins`).

### 3. 1D Wasserstein & Reference-Standardized Wasserstein

- **Raw 1D Wasserstein-1 (`feature_wasserstein_1d`)**: Exact Earth Mover's Distance `scipy.stats.wasserstein_distance(ref_valid_j, comp_valid_j)`.
- **Reference-Standardized Wasserstein (`feature_standardized_wasserstein`)**: Divided by reference sample standard deviation `ref_std = np.std(ref_valid_j, ddof=1)`:
  - If `ref_std > zero_threshold`: `W_1 / ref_std`.
  - If `ref_std <= zero_threshold` (zero reference variance): `0.0` if `W_1 <= zero_threshold`, or **`None`** (recorded in `undefined_standardized_wasserstein_features`) if `W_1 > zero_threshold`.

### 4. Multivariate Energy Distance (Diagnostic Only)

To detect joint correlation changes even when 1D marginals shift modestly, `audit_drift` computes the **square-root Szekely–Rizzo multivariate Energy Distance**:

```text
E_dist(X, Y) = sqrt(max(0, 2 * E||X - Y||_2 - E||X - X'||_2 - E||Y - Y'||_2))
```

- Computed **only on complete finite evaluated rows** (rows where every feature is simultaneously evaluated and finite), requiring `n_complete_ref >= min_samples` and `n_complete_comp >= min_samples` (otherwise `None`).
- Coordinates are scaled by `ref_std` (`ddof=1` across complete reference rows, falling back to `1.0` where `ref_std <= zero_threshold`).
- Reported strictly as a diagnostic metric (`energy_distance_convention = "square_root"`).

### 5. Global Importance Ranking Comparison

Separate from distributional shift, `audit_drift` evaluates whether overall feature priority changed by computing `mean(|valid_values|)` per feature in each batch:

- `top_importance_feature_reference` and `top_importance_feature_comparison` (ties broken alphabetically by feature name), plus boolean `top_importance_feature_changed`.
- `importance_ranking_spearman`: Spearman correlation across common ranked features (`None` if `< 2` common features or all magnitudes tied).

### Returned `metrics` Keys

| Key | Type | Meaning |
| --- | --- | --- |
| `mean_psi` / `max_psi` | `Optional[float]` | Mean and max PSI across assessable features. |
| `mean_wasserstein_1d` / `max_wasserstein_1d` | `Optional[float]` | Mean and max raw 1D Wasserstein distance. |
| `mean_standardized_wasserstein` / `max_standardized_wasserstein` | `Optional[float]` | Mean and max `W_1 / ref_std` across features with defined standardized values. |
| `multivariate_energy_distance` | `Optional[float]` | Reference-scaled square-root Energy Distance (`None` if insufficient complete rows). |
| `feature_psi` / `feature_wasserstein_1d` / `feature_standardized_wasserstein` | `Dict[str, Optional[float]]` | Per-feature drift maps keyed by canonical feature name. |
| `feature_reference_std` / `feature_effective_bins` / `feature_valid_counts` | `Dict[str, ...]` | Reference `ddof=1` std, effective PSI bin count, and `{"reference": n_r, "comparison": n_c}` counts per feature. |
| `n_features` / `assessable_features_count` / `insufficient_data_features_count` / `insufficient_data_features` | `int` / `List[str]` | Feature counts and excluded low-sample features. |
| `zero_variance_features` / `undefined_standardized_wasserstein_features` | `List[str]` | Zero-reference-variance features and those with undefined standardized Wasserstein due to nonzero shift. |
| `low_bin_resolution_features` / `low_sample_bin_resolution_features` / `tied_quantile_bin_resolution_features` / `low_cardinality_features` | `List[str]` | Diagnostic lists explaining why `effective_bins < n_bins` when applicable. |
| `reference_samples` / `comparison_samples` | `int` | Total row counts of each batch. |
| `energy_complete_reference_samples` / `energy_complete_comparison_samples` | `int` | Complete finite evaluated row counts used for Energy Distance. |
| `energy_distance_convention` | `str` | Fixed `"square_root"`. |
| `reference_nonfinite_evaluated_count` / `comparison_nonfinite_evaluated_count` | `int` | Excluded non-finite evaluated entries in each batch. |
| `feature_names` / `features_realigned` | `List[str]` / `bool` | Canonical feature list and whether `comparison_batch` columns were reordered. |
| `importance_ranking_spearman` / `top_importance_feature_reference` / `top_importance_feature_comparison` / `top_importance_feature_changed` | various | Global `mean(|attr|)` importance ranking diagnostics. |
| `n_bins` / `eps` / `min_samples` / `zero_threshold` / `target_class` | various | Effective configuration parameters. |

### `score` and `metadata`

- `report.score`: Always `None` (`report.metadata["composite_scoring"] == "deferred"`).
- `report.metadata`: Records `"n_bins"`, `"eps"`, `"min_samples"`, `"zero_threshold"`, `"target_class"`, `"features_realigned"`, and `"composite_scoring"`.

---

## Interpreting Findings & Caveats

| Condition | Finding Title | Severity |
| --- | --- | --- |
| `reference_nonfinite_evaluated_count > 0` or `comparison_nonfinite_evaluated_count > 0` | `"Non-Finite Values Detected in Evaluated Attributions"` | `CRITICAL` |
| Not `is_assessed` | `"Insufficient Data for Attribution Drift Assessment"` | `INFO` |
| `is_assessed` | `"Population Stability Index (PSI) Evaluated"` | `INFO` |
| `mean_standardized_wasserstein is not None` vs `None` | `"Wasserstein-1 Distance Evaluated"` / `"Standardized Wasserstein Distance Unavailable"` | `INFO` |
| `multivariate_energy_distance is not None` vs `None` | `"Multivariate Energy Distance Diagnostic"` / `"Multivariate Energy Distance Unavailable"` | `INFO` |
| `zero_variance_features` non-empty | `"Zero-Variance Reference Features Observed"` | `INFO` |
| `insufficient_data_features` non-empty (when assessed) | `"Features Excluded Due to Insufficient Observations"` | `INFO` |
| Reduced PSI bin resolution observed | `"Reduced PSI Bin Resolution Observed"` | `INFO` |
| `top_importance_feature_changed` or `importance_ranking_spearman < 1.0` | `"Global Feature Importance Ranking Comparison"` | `INFO` |

```{important}
**No Hardcoded Universal PSI Severity Cutoffs (`0.1` / `0.25`)**

Notice that `audit_drift` emits **`Severity.CRITICAL` only for non-finite (`NaN`/`Inf`) values** in evaluated entries, and reports **all distributional drift findings (`PSI`, `Wasserstein`, `Energy Distance`, ranking comparison) at `Severity.INFO`**. Classic credit-scoring rules of thumb (such as `PSI > 0.1` warning or `PSI > 0.25` alert) depend heavily on sample size, quantile resolution, smoothing floor `eps`, and feature cardinality; `xai-auditor` intentionally reports exact raw values and bin metadata rather than hardcoding uncalibrated drift thresholds.
```

---

## Conditions Producing Missing or Unassessed Results

- `report.is_assessed` is `False` (and `mean_psi`, `max_psi`, `mean_wasserstein_1d`, `max_wasserstein_1d`, `mean_standardized_wasserstein`, `max_standardized_wasserstein` are all `None`) when **every** feature has `< min_samples` finite evaluated observations in either batch.
- `mean_standardized_wasserstein` and `max_standardized_wasserstein` are `None` if all assessable features had zero reference variance with nonzero comparison shift (raw `mean_wasserstein_1d` and `mean_psi` are still computed!).
- `multivariate_energy_distance` is `None` whenever either batch has fewer than `min_samples` completely evaluated finite rows (for instance, sparse LIME batches where no row evaluates all features simultaneously).
- `importance_ranking_spearman` is `None` when fewer than 2 common ranked features exist or all mean magnitudes are tied.

---

## Runnable Example

```python
import numpy as np
from xai_auditor import ExplanationBatch, audit_drift

rng = np.random.default_rng(42)
features = ["age", "income", "utilization", "tenure"]

# Reference attribution batch (100 instances)
ref_vals = np.column_stack([
    rng.normal(0.50, 0.10, size=100),   # age (top driver)
    rng.normal(-0.30, 0.08, size=100),  # income
    rng.normal(0.15, 0.05, size=100),   # utilization
    rng.normal(0.05, 0.02, size=100),   # tenure
])
ref_batch = ExplanationBatch(ref_vals, feature_names=features, explainer_name="shap")

# Shifted comparison batch (80 instances) with reordered columns:
# utilization surges to become the top driver while age stays near reference
comp_vals_reordered = np.column_stack([
    rng.normal(0.75, 0.09, size=80),    # utilization shifted strongly upward
    rng.normal(0.05, 0.02, size=80),    # tenure unchanged
    rng.normal(-0.31, 0.08, size=80),   # income nearly unchanged
    rng.normal(0.51, 0.10, size=80),    # age nearly unchanged
])
comp_batch = ExplanationBatch(
    comp_vals_reordered,
    feature_names=["utilization", "tenure", "income", "age"],
    explainer_name="shap",
)

report = audit_drift(ref_batch, comp_batch, n_bins=10, eps=1e-4)

print("Assessed:", report.is_assessed)
print("Score:", report.score)
print("Features realigned:", report.metrics["features_realigned"])
print("Mean PSI:", round(report.metrics["mean_psi"], 4), "| Max PSI:", round(report.metrics["max_psi"], 4))
print("Mean Std Wasserstein:", round(report.metrics["mean_standardized_wasserstein"], 4))
print("Energy Distance (sqrt):", round(report.metrics["multivariate_energy_distance"], 4))
print("Top feature:", report.metrics["top_importance_feature_reference"], "->", report.metrics["top_importance_feature_comparison"],
      "| Changed:", report.metrics["top_importance_feature_changed"])
print("Importance Spearman:", round(report.metrics["importance_ranking_spearman"], 4))
```

Observed output:

```text
Assessed: True
Score: None
Features realigned: True
Mean PSI: 2.2359 | Max PSI: 8.281
Mean Std Wasserstein: 3.0938
Energy Distance (sqrt): 4.2342
Top feature: age -> utilization | Changed: True
Importance Spearman: 0.4
```

---

## Limitations & Recommended Use Cases

- **Recommended use cases**: Production attribution monitoring comparing training/validation explanation baselines against recent production slices, detecting feature-priority swaps across model retrains, and spotting sparse-cohort drift where sample sizes or feature orders differ between batches.
- **Limitations**:
  - Measures drift in *explanations*, which can arise from data covariate shift, model retraining, or changes in explainer configuration/background baseline—pair with input-feature and prediction monitoring to isolate root causes.
  - Multivariate Energy Distance requires complete finite evaluated rows (`n_complete >= min_samples`), so sparse local explainers (such as LIME evaluating `k < n_features` per instance) normally yield `multivariate_energy_distance=None` while still evaluating 1D PSI and Wasserstein per feature.
  - Because PSI discretization depends on `n_bins`, `eps`, and reference tie structure, inspect `feature_effective_bins` and `feature_standardized_wasserstein` alongside `feature_psi`.
