# Consistency (`audit_consistency`)

## Purpose

{func}`~xai_auditor.audit_consistency` measures **cross-explainer ranking concordance**: how strongly two or more explanation methods agree on the relative importance ordering of features for the **same instances and prediction target**.

It answers:

- **Do different explainers (for example, SHAP vs. LIME vs. Integrated Gradients) agree on the single most important feature (Top-1 dominance)?**
- **How closely do their top-weighted feature rankings (RBO), top-k feature sets (Jaccard), full rankings (Spearman), and multi-explainer consensus (Kendall's *W*) align?**

Consistency evaluates agreement *among explainers*, not agreement with the ground-truth model: **two explainers can be 100% consistent with each other and both unfaithful to the model**.

---

## Signature & Inputs

```python
from xai_auditor import audit_consistency

audit_consistency(
    batches,
    top_k=5,
    rbo_p=0.9,
    metadata=None,
) -> AuditReport
```

See also the API reference: {func}`xai_auditor.audit_consistency`.

### Parameters

| Parameter | Type | Default | Description |
| --- | --- | --- | --- |
| `batches` | `Sequence[ExplanationBatch]` | *Required* | Sequence of `>= 2` `ExplanationBatch` objects covering the same `n_instances` in the same row order and non-conflicting `target_class`. |
| `top_k` | `int` | `5` | Positive integer (`>= 1`, booleans/floats rejected) cutoff used for Top-K Jaccard set overlap. |
| `rbo_p` | `float` | `0.9` | Rank-Biased Overlap persistence parameter strictly in `(0.0, 1.0)`. Higher values weight deeper ranks more strongly; lower values concentrate weight on the very top ranks. |
| `metadata` | `Optional[Dict[str, Any]]` | `None` | Optional extra metadata dictionary; authoritative keys (`n_batches`, `explainer_names`, `target_class`) cannot be overwritten. |

### Input Alignment & Disambiguation Rules

- **Canonical feature alignment by name**: Batches are aligned **by feature name**, not column position. Column orders may differ across batches, and batches do not even have to contain identical feature sets—only common finite evaluated features per instance are compared.
- **Instance count & target class compatibility**: All batches must have identical `n_instances` ({exc}`~xai_auditor.ShapeMismatchError` otherwise). If two batches specify different non-`None` `target_class` values, {exc}`~xai_auditor.ValidationError` is raised; mixing one batch with `target_class=1` and another with `target_class=None` is allowed and adopts `1` as the resolved metadata `target_class`.
- **Duplicate explainer names**: If multiple batches share the same `explainer_name` (e.g., two `"shap"` runs), `audit_consistency` disambiguates keys as `f"{explainer_name}_{idx}"` (e.g., `"shap_0"`, `"shap_1"`) so pairwise report keys remain unique.

### Raises

- {exc}`~xai_auditor.ValidationError`: If `batches` is not a valid sequence of `>= 2` `ExplanationBatch` instances, `top_k` or `rbo_p` is out of range/wrong type, or `target_class` conflicts across batches.
- {exc}`~xai_auditor.ShapeMismatchError`: If batches have different `n_instances`.

---

## Methodology & Implemented Metrics

### 1. Ranking Construction (Absolute Magnitude vs. Sign)

For every instance `i` and explainer batch `b`:

1. Extract only features that are **evaluated** (`evaluated_mask[i, j] == True` when masked, or all columns if `None`) **and finite** (`isfinite(values[i, j])`).
2. Rank features **by absolute attribution magnitude `|a|`** descending, breaking exact ties deterministically ascending by canonical feature name: `sort key = (-|a|, feature_name)`.

```{warning}
**Importance ranking ignores attribution sign (`+` vs. `-`) and raw scale.**

Because `audit_consistency` sorts by `|a|`, an explainer assigning `+0.80` to `income` and an explainer assigning `-0.80` to `income` treat `income` identically as the top-ranked feature, and multiplying an explainer's vector by any positive constant leaves every consistency metric unchanged.
```

### 2. Pairwise & Multi-Explainer Metrics

For every pair of batches `(A, B)` and every instance `i`, intersect their valid feature maps to get the **common finite evaluated features** `C = valid_A[i] ∩ valid_B[i]`. Both explainers are re-sorted over `C`:

- **Rank-Biased Overlap (`mean_rbo`)**: Requires `|C| >= 1` (otherwise the comparison is unavailable and `unavailable_comparisons_count` increments). Over depth `d = 1..|C|` (using `p = rbo_p`):
  - Computes cumulative set agreement `|A_{1:d} ∩ B_{1:d}| / d` weighted by `(1 - p) * p^(d - 1)`, plus residual weight `(|A_{1:|C|} ∩ B_{1:|C|}| / |C|) * p^|C|`. Always lies in `[0.0, 1.0]`.
- **Top-K Jaccard (`mean_top_k_jaccard`)**: Requires `|C| >= 1`. Computes `|TopK(A_C) ∩ TopK(B_C)| / |TopK(A_C) ∪ TopK(B_C)|` in `[0.0, 1.0]`, where `TopK` takes the first `min(top_k, |C|)` features from the restricted ranking on `C`.
- **Spearman Rank Correlation (`mean_spearman`)**: Requires `|C| >= 2` and non-zero rank variance in both rankings. Converts magnitudes on `C` to fractional average ranks (`scipy.stats.rankdata(-mags, method="average")`) and computes their Pearson correlation in `[-1.0, 1.0]`. Returns `None` if `< 2` common features or if all features are tied in either ranking.
- **Kendall's Coefficient of Concordance (`kendalls_w`)**: Computed per instance **only when `n_batches >= 3`** and the intersection of valid features across **all** explainers simultaneously has `>= 2` features. Applies the tie-corrected formula `W = 12 * S / (m^2 * (n^3 - n) - m * sum(T_i))` in `[0.0, 1.0]`, where `T_i = sum(t^3 - t)` for tie groups of size `t`. Aggregates as the mean across assessable instances (`None` when `n_batches == 2` or no instance meets the criteria).
- **Top-1 Dominance Agreement (`top_1_dominance_agreement`)**: On instances where every explainer has at least one finite evaluated feature, the fraction of instances where **all** explainers select the exact same top feature (`ranked_full[0]`).

### Returned `metrics` Keys

| Key | Type | Meaning |
| --- | --- | --- |
| `mean_rbo` | `Optional[float]` | Mean RBO across all assessed pairwise instance comparisons. |
| `mean_top_k_jaccard` | `Optional[float]` | Mean Top-K Jaccard across all assessed pairwise instance comparisons. |
| `mean_spearman` | `Optional[float]` | Mean Spearman rank correlation across valid pairwise comparisons (`|C| >= 2`, non-zero rank variance). |
| `kendalls_w` | `Optional[float]` | Mean tie-corrected Kendall's *W* across instances (`None` when `< 3` explainers or insufficient common features). |
| `top_1_dominance_agreement` | `Optional[float]` | Fraction of assessable instances where all explainers share the exact same top-1 feature (`None` if `0` assessable instances). |
| `n_instances` / `n_explainers` | `int` / `int` | Number of instances and number of batches compared. |
| `explainer_names` | `List[str]` | Resolved (disambiguated if needed) explainer names. |
| `top_k` / `rbo_p` | `int` / `float` | Configured Top-K cutoff and RBO persistence parameter. |
| `assessable_top_1_instances` / `top_1_dominance_matches` | `int` / `int` | Denominator and numerator for `top_1_dominance_agreement`. |
| `total_pairwise_comparisons` | `int` | `C(n_explainers, 2) * n_instances`. |
| `assessed_pairwise_comparisons` | `int` | Pairwise instance comparisons with `>= 1` common finite evaluated feature. |
| `unavailable_comparisons_count` | `int` | Pairwise instance comparisons with `0` common finite evaluated features. |
| `pairwise_results` | `Dict[str, Dict[str, Any]]` | Per-pair dictionary (`"A_vs_B"`) with `mean_rbo`, `mean_top_k_jaccard`, `mean_spearman`, `mean_common_features`, and `assessed_comparisons`. |
| `per_instance_results` | `List[Dict[str, Any]]` | Per-instance breakdown with `top_1_features`, `top_1_match`, `kendalls_w`, and `pairs`. |

### `score` and `metadata`

- `report.score`: Always `None`.
- `report.metadata`: Contains canonical `"n_batches"`, `"explainer_names"`, `"target_class"` alongside any user-supplied `metadata`.

---

## Interpreting Findings & Caveats

All findings emitted by `audit_consistency` have `Severity.INFO`—the auditor does not impose arbitrary pass/fail cutoffs on rank agreement:

- `"Top-1 Dominance Agreement Evaluated"` (when `top_1_dominance_agreement` is not `None`)
- `"Aggregate Rank-Biased Overlap (RBO)"` (when `mean_rbo` is not `None`)
- `"Top-K Feature Set Overlap (Jaccard)"` (when `mean_top_k_jaccard` is not `None`)
- `"Spearman Rank Correlation"` (when `mean_spearman` is not `None`)
- `"Kendall's Coefficient of Concordance (W)"` or `"Kendall's W Unavailable"` (emitted whenever `n_explainers >= 3`)
- `"Unavailable Pairwise Comparisons Observed"` (when `unavailable_comparisons_count > 0`)

Key interpretation cautions:

- **High RBO / low Spearman**: Normal when explainers agree closely on the top 2–3 drivers while ranking noisy low-importance tail features differently.
- **Exact zero ties**: Ties in `|a|` break alphabetically by feature name for RBO and Top-K Jaccard, whereas Spearman and Kendall's *W* use average fractional ranks (`rankdata(..., method="average")`). Consequently, identical all-zero vectors yield `Spearman = None` (zero variance) and `Kendall's W = None` (denominator `= 0`), while `RBO = 1.0` on identical feature name orderings.
- **Sparse vs. dense mixing**: Comparing LIME (evaluating `k` features) with SHAP (evaluating all features) restricts pairwise comparisons to the `k` evaluated LIME features. That prevents unmeasured LIME zeros from corrupting rankings, but means `|C|` may be small (`pairwise_results[pair]["mean_common_features"]` tracks this explicitly).

---

## Conditions Producing Missing or Unassessed Results

- `report.is_assessed` is `False` when `mean_rbo is None`, `top_1_dominance_agreement is None`, and `kendalls_w is None` (for instance, every batch has all entries non-finite or `evaluated_mask` all `False`, or batches evaluate disjoint sparse feature subsets on every instance).
- `mean_spearman` becomes `None` if every pairwise comparison has `< 2` common finite evaluated features or zero rank variance (all tied magnitudes).
- `kendalls_w` is always `None` when comparing only `2` batches, or when `< 2` common finite evaluated features exist across all `>= 3` batches simultaneously.

---

## Runnable Example

```python
import numpy as np
from xai_auditor import ExplanationBatch, audit_consistency

features = ["age", "income", "utilization", "tenure"]

shap_batch = ExplanationBatch(
    values=np.array([
        [0.45, -0.32, 0.15, 0.04],
        [0.12, 0.58, -0.25, 0.03],
        [0.50, -0.22, 0.18, -0.05],
    ]),
    feature_names=features,
    explainer_name="shap",
)

# Column order differs; audit_consistency aligns by feature name automatically
ig_batch = ExplanationBatch(
    values=np.array([
        [0.03, 0.41, 0.19, -0.28],
        [0.02, 0.14, -0.22, 0.61],
        [0.04, 0.47, 0.12, -0.30],
    ]),
    feature_names=["tenure", "age", "utilization", "income"],
    explainer_name="integrated_gradients",
)

# Sparse third explainer (e.g., LIME evaluating top-3 features per row)
lime_batch = ExplanationBatch(
    values=np.array([
        [0.39, -0.24, 0.11, 0.0],
        [0.10, 0.52, -0.20, 0.0],
        [0.44, -0.27, 0.13, 0.0],
    ]),
    feature_names=features,
    explainer_name="lime",
    evaluated_mask=np.array([
        [True, True, True, False],
        [True, True, True, False],
        [True, True, True, False],
    ]),
)

report = audit_consistency([shap_batch, ig_batch, lime_batch], top_k=2, rbo_p=0.9)

print("Assessed:", report.is_assessed)
print("Score:", report.score)
print("Mean RBO:", round(report.metrics["mean_rbo"], 4))
print("Mean Top-2 Jaccard:", round(report.metrics["mean_top_k_jaccard"], 4))
print("Mean Spearman:", round(report.metrics["mean_spearman"], 4))
print("Kendall's W:", round(report.metrics["kendalls_w"], 4))
print("Top-1 dominance:", report.metrics["top_1_dominance_agreement"])
```

Observed output:

```text
Assessed: True
Score: None
Mean RBO: 1.0
Mean Top-2 Jaccard: 1.0
Mean Spearman: 1.0
Kendall's W: 1.0
Top-1 dominance: 1.0
```

---

## Limitations & Recommended Use Cases

- **Recommended use cases**: Comparing heterogeneous explainers (e.g., TreeSHAP vs. KernelSHAP vs. LIME) on the same evaluation slice, measuring agreement across hyperparameter settings (`top_k`, `num_samples`), and checking Top-1 driver stability across explanation providers.
- **Limitations**:
  - Measures agreement between explainers, **not ground-truth correctness or faithfulness**; pair with {doc}`fidelity` when a model is available.
  - Ignores attribution signs (`+0.5` vs `-0.5`) and scale differences.
  - Requires identical instance ordering (`n_instances` rows representing the exact same instances across all batches).
