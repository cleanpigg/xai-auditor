# Manipulation Resistance (`audit_manipulation`)

## Purpose

{func}`~xai_auditor.audit_manipulation` empirically tests **attribution sensitivity to small, prediction-invariant input perturbations**. For each evaluation instance, it searches a local empirical neighborhood for perturbed inputs whose model prediction stays within a small tolerance of the original prediction, then measures how much the explainer's attribution magnitudes (RAS) and feature rankings (RBO) change across those accepted perturbations.

It answers:

- **When model predictions barely change under local perturbations, how stable are the explainer's attribution vectors (`mean_ras`) and feature importance rankings (`mean_rbo`)?**

`audit_manipulation` is the **only** dimension in `xai-auditor` v1.0.0 that computes a bounded integer `0`–`100` `score`. Even so, that score is a **bounded empirical sampling heuristic, not a security guarantee, exhaustive worst-case attack bound, or measure of causal accuracy**.

---

## Signature & Inputs

```python
from xai_auditor import audit_manipulation

audit_manipulation(
    batch,
    model,
    explainer,
    background_data,
    n_candidates=50,
    max_accepted=3,
    perturbation_radius=0.05,
    target_class=None,
    evaluation_data=None,
    y=None,
    task=None,
    rbo_p=0.9,
    zero_threshold=1e-12,
    categorical_features=None,
    random_state=42,
    metadata=None,
    **kwargs,
) -> AuditReport
```

See also the API reference: {func}`xai_auditor.audit_manipulation`.

### Parameters

| Parameter | Type | Default | Description |
| --- | --- | --- | --- |
| `batch` | `ExplanationBatch` | *Required* | Baseline explanations for `evaluation_data`. All evaluated entries must be finite (`NaN`/`Inf` raises {exc}`~xai_auditor.NumericalIntegrityError`). Provides baseline attributions for accepted candidate comparisons. |
| `model` | `Any` | *Required* | Live model (`callable`, `.predict_proba`, or `.predict`). For classification, continuous class probabilities in `[0, 1]` are required (discrete integers/booleans are rejected). |
| `explainer` | `Any` | *Required* | Callable `explainer(X)`, `.shap_values` object, or LIME `.explain_instance` object. |
| `background_data` | `Any` | *Required* | Empirical 2D array or `pandas.DataFrame` (`>= 1` row) used for feature scales, clipping bounds, categorical detection, and empirical category frequencies. Numerical columns must be finite. |
| `n_candidates` | `int` | `50` | Maximum random candidate perturbations tested per instance (`>= 1`, booleans rejected). |
| `max_accepted` | `int` | `3` | Maximum accepted prediction-invariant perturbations per instance (`>= 1`); candidate generation stops early for an instance once `max_accepted` is reached. |
| `perturbation_radius` | `float` | `0.05` | Positive finite scale (`> 0`). Numerical features sample `N(0, perturbation_radius * std_j)` clipped to empirical `[min_j, max_j]`; categorical features resample with probability `min(1.0, perturbation_radius * 5.0)`. |
| `target_class` | `Optional[int]` | `None` | Non-negative class index for multiclass probability outputs (defaults to `batch.target_class`; mandatory for `>2`-class models; defaults to class `1` for 2-column binary outputs). |
| `evaluation_data` | `Optional[Any]` | `None` | 2D array or `pandas.DataFrame` matching `batch`. Falls back to `kwargs` (`X_eval`, `X`, `data`) or `batch.metadata` (`data`, `X`, `evaluation_data`, `instances`). |
| `y` | `Optional[Any]` | `None` | Target vector (1D or `(n, 1)`) **required for regression** tasks to compute prediction invariance tolerance `0.05 * std(y)`. Falls back to `kwargs` (`y_bg`, `y_train`, `y_background`, `targets`) or `batch.metadata["y"]`. |
| `task` | `Optional[str]` | `None` | Explicit `"classification"` or `"regression"`. Auto-detected when `None` from output shape, `_estimator_type` / `__sklearn_tags__`, `.predict_proba`, `target_class`, or `y`. |
| `rbo_p` | `float` | `0.9` | Rank-Biased Overlap persistence parameter strictly in `(0.0, 1.0)`. |
| `zero_threshold` | `float` | `1e-12` | Non-negative finite threshold (`>= 0.0`). Accepted perturbations whose baseline attribution L2 norm `||orig_common||_2 <= zero_threshold` are excluded from RAS division rather than inventing an epsilon denominator. |
| `categorical_features` | `Optional[Sequence[Union[int, str]]]` | `None` | Explicit 0-based indices or feature names treated as categorical. When `None`, auto-detected via the same heuristic as {doc}`stability` (non-numeric or `1..4` finite integer-valued unique entries). |
| `random_state` | `Optional[Union[int, np.random.RandomState]]` | `42` | Integer seed, `RandomState`, or `None` controlling random candidate sampling. |
| `metadata` | `Optional[Dict[str, Any]]` | `None` | Optional extra metadata; canonical config keys cannot be overwritten. |
| `**kwargs` | `Any` | — | Backward-compatibility aliases for `evaluation_data` and `y`. |

### Raises

- {exc}`~xai_auditor.ValidationError`: If `batch`, `model`, `explainer`, parameters, `task`, `categorical_features`, `target_class`, or DataFrame columns are invalid, if discrete class integers/booleans or out-of-`[0, 1]` probabilities are returned for classification, or if `y` is omitted for regression.
- {exc}`~xai_auditor.ShapeMismatchError`: If data/prediction shapes or `y` dimensions mismatch, or `target_class` is out of bounds.
- {exc}`~xai_auditor.NumericalIntegrityError`: If baseline evaluated attributions, numerical `background_data`, model predictions, `y`, or perturbed explainer outputs contain `NaN` or `Inf`.

---

## Methodology & Implemented Metrics

### 1. Prediction-Invariance Criterion

Task type (`"classification"` or `"regression"`) determines the acceptance band around each instance's original prediction `f(x)`:

- **Classification**: `|p_target(x') - p_target(x)| <= 0.02`. (2D classification outputs must also have entries in `[0, 1]` whose rows sum to `1.0` within `1e-4`.)
- **Regression**: `|f(x') - f(x)| <= 0.05 * std(y)`, where `std(y)` is population standard deviation `np.std(y, ddof=0)`. If `std(y) == 0.0`, exact prediction equality (`tolerance = 0.0`, `zero_target_std = True`) is enforced without substituting an arbitrary threshold.

### 2. Candidate Sampling & Acceptance Loop

For each instance `i`, `audit_manipulation` iterates up to `n_candidates` times until `max_accepted` candidates are accepted:

1. Generate a perturbed neighbor `x_cand` using empirical feature statistics from `background_data` (Gaussian jitter `N(0, perturbation_radius * feat_stds[j])` clipped independently to `[feat_mins[j], feat_maxs[j]]` when `feat_stds[j] > 1e-12`; categorical resampling with probability `min(1.0, perturbation_radius * 5.0)`).
2. Compute normalized input distance `d_x`. If `d_x <= 1e-12`, reject immediately (`rejected_unchanged_candidate_count`) **without invoking the explainer**.
3. Evaluate model prediction `f_cand` on `x_cand`. If `|f_cand - orig_pred| > pred_tolerance`, reject (`rejected_prediction_shift_count`) **without invoking the explainer**.
4. Otherwise accept the candidate, invoke the explainer on `x_cand`, and compare perturbed attributions `pert_attr` against baseline `batch.values[i]`.

### 3. RAS, RBO, and Bounded Heuristic Score

For each accepted candidate comparison, collect **commonly evaluated features** `common_indices = orig_mask & pert_mask`:

- If `common_indices` is empty, increment `excluded_no_common_features_count`, `excluded_ras_comparisons_count`, and `excluded_rbo_comparisons_count`, and skip both metrics for that candidate.
- **Relative Attribution Shift (RAS)**:
  - Compute `orig_norm = ||orig_attr[common_indices]||_2` and `diff_norm = ||pert_attr[common_indices] - orig_attr[common_indices]||_2`.
  - If `orig_norm <= zero_threshold`: exclude from RAS (`excluded_ras_zero_baseline_count`, tracking `diff_norm <= zero_threshold` vs `diff_norm > zero_threshold` separately) without fabricating a denominator.
  - Otherwise `ras = diff_norm / orig_norm` (`valid_ras_comparisons_count += 1`).
- **Prediction-Invariant RBO**:
  - Rank common feature names descending by `|orig_attr|` and `|pert_attr|` (tie-break ascending by feature name) and compute `_compute_rbo(ranked_orig, ranked_pert, p=rbo_p)` in `[0.0, 1.0]`.
- **Aggregate Metrics & `manipulation_score`**:
  - `mean_ras` = mean over all valid RAS comparisons (`None` if none).
  - `mean_rbo` = mean over all valid RBO comparisons (`None` if none).
  - When `accepted_perturbations > 0` and both `mean_ras is not None` and `mean_rbo is not None`:

    ```python
    score_val = 100.0 - min(80.0, mean_ras * 50.0 + (1.0 - mean_rbo) * 40.0)
    score = max(0, min(100, int(round(score_val))))
    ```

    Because the penalty term `mean_ras * 50.0 + (1.0 - mean_rbo) * 40.0` is capped at `80.0`, computed integer scores always fall in **`[20, 100]`** whenever valid RAS and RBO comparisons exist, and **`None`** otherwise.

### Returned `metrics` Keys

| Key | Type | Meaning |
| --- | --- | --- |
| `mean_ras` | `Optional[float]` | Mean Relative Attribution Shift across valid accepted comparisons (`>= 0`). |
| `mean_rbo` | `Optional[float]` | Mean Rank-Biased Overlap across valid accepted comparisons (`[0, 1]`). |
| `manipulation_score` | `Optional[int]` | Identical to `report.score`: bounded `0`–`100` heuristic score, or `None`. |
| `n_instances` / `n_features` | `int` / `int` | Batch row and column counts. |
| `instances_with_accepted_perturbations` / `instances_without_accepted_perturbations` | `int` / `int` | Count of eligible vs. ineligible instances. |
| `candidate_attempts` / `accepted_perturbations` / `perturbation_acceptance_rate` | `int` / `int` / `float` | Candidate budget usage and overall acceptance ratio. |
| `rejected_prediction_shift_count` / `rejected_unchanged_candidate_count` | `int` / `int` | Candidates rejected for exceeding prediction tolerance or having `d_x <= 1e-12`. |
| `valid_ras_comparisons_count` / `excluded_ras_comparisons_count` | `int` / `int` | RAS numerator counts (included vs. excluded). |
| `excluded_ras_zero_baseline_count` / `excluded_ras_zero_orig_zero_shift_count` / `excluded_ras_zero_orig_nonzero_shift_count` | `int` | Breakdown of RAS exclusions due to `||orig_common||_2 <= zero_threshold`. |
| `valid_rbo_comparisons_count` / `excluded_rbo_comparisons_count` / `excluded_no_common_features_count` | `int` | RBO comparison counts and sparse disjoint-mask exclusions. |
| `task_type` / `prediction_tolerance` / `target_std` / `zero_target_std` / `target_class` | various | Resolved task configuration and prediction tolerance details. |
| `n_candidates` / `max_accepted` / `perturbation_radius` / `rbo_p` / `zero_threshold` | various | Effective sampling and metric parameters. |
| `per_instance_results` | `List[Dict[str, Any]]` | Per-instance counts, eligibility flag, `mean_ras`, and `mean_rbo`. |

---

## Interpreting Findings & Caveats

All findings emitted by `audit_manipulation` carry **`Severity.INFO`**, including `"Insufficient Prediction-Invariant Perturbations"`, `"Mean Relative Attribution Shift (RAS) Evaluated"` (or `"Unavailable"`), `"Mean Prediction-Invariant RBO Evaluated"`, `"Manipulation Score Evaluated"`, `"Partially Eligible Instances Observed"`, `"Excluded Attribution Comparisons Observed"`, and `"Zero Target Standard Deviation in Regression Task"`.

```{warning}
**Important Scope Boundaries on `manipulation_score`**

1. **`manipulation_score` is a bounded heuristic, not certified security or adversarial robustness.**
   The auditor tests random isotropic empirical-scale Gaussian/categorical samples within `perturbation_radius` (default `50` draws per instance)—it does **not** solve gradient-based or evolutionary adversarial explanation attacks (where an adversary explicitly optimizes inputs to fool the explainer while matching model predictions). A score of `95/100` means the explainer was resilient to random local prediction-invariant jitter, **not** that the explainer is immune to targeted adversarial manipulation.
2. **Minimum possible non-`None` score is `20`, not `0`.**
   Because the formula caps total penalty via `min(80.0, ...)`, even extreme relative shifts (`mean_ras = 10.0`, `mean_rbo = 0.0`) yield `100 - 80 = 20`. Read `mean_ras` and `mean_rbo` directly when comparing high-shift regimes.
3. **Low manipulation sensitivity does not imply model faithfulness.**
   Prediction-invariant consistency checks relative invariance; pair with {doc}`fidelity` to confirm attributions actually drive model predictions.
```

---

## Conditions Producing Missing or Unassessed Results

- **`accepted_perturbations == 0`**: `mean_ras`, `mean_rbo`, and `score` (`manipulation_score`) are all `None`, and `report.is_assessed` is `False` (common if `perturbation_radius` is too large relative to model slope, or all features are near-constant so `d_x <= 1e-12`).
- **Zero baseline norms across all accepted perturbations**: If `accepted_perturbations > 0` and common features exist (`valid_rbo_comparisons_count > 0`), but every accepted comparison has `||orig_common||_2 <= zero_threshold`, then `mean_ras` and `score` are `None` while `mean_rbo` is still populated and `report.is_assessed` is `True`.
- **Disjoint sparse masks on all accepted perturbations**: `mean_ras`, `mean_rbo`, and `score` are all `None` and `report.is_assessed` is `False`.

---

## Runnable Example

```python
import numpy as np
from xai_auditor import ExplanationBatch, audit_manipulation

rng = np.random.default_rng(42)
X_bg = rng.normal(0.0, 1.0, size=(80, 4))
y_bg = 3.0 * X_bg[:, 0] - 1.5 * X_bg[:, 1] + 0.05 * X_bg[:, 2]
X_eval = np.array([
    [1.0, -0.5, 0.2, 0.4],
    [-0.8, 1.2, -0.3, -0.6],
    [0.5, 0.4, 0.7, 0.1],
])

# Linear model ignores feature 3 (w3 = 0.0)
def reg_model(X):
    X_arr = np.asarray(X, dtype=float)
    return 3.0 * X_arr[:, 0] - 1.5 * X_arr[:, 1] + 0.05 * X_arr[:, 2]

# Fragile explainer adds spurious oscillations along irrelevant feature 3
def fragile_explainer(X):
    X_arr = np.asarray(X, dtype=float)
    w = np.array([3.0, -1.5, 0.05, 0.0])
    attrs = X_arr * w
    attrs[:, 3] = 2.5 * np.sin(25.0 * X_arr[:, 3])
    return attrs

features = ["f0", "f1", "f2", "irrelevant_f3"]
base_batch = ExplanationBatch(
    values=fragile_explainer(X_eval),
    feature_names=features,
    explainer_name="fragile_demo",
)

report = audit_manipulation(
    batch=base_batch,
    model=reg_model,
    explainer=fragile_explainer,
    background_data=X_bg,
    evaluation_data=X_eval,
    y=y_bg,
    task="regression",
    n_candidates=50,
    max_accepted=3,
    perturbation_radius=0.05,
    random_state=42,
)

print("Assessed:", report.is_assessed)
print("Manipulation score:", report.score)
print("Accepted / Attempts:", f"{report.metrics['accepted_perturbations']} / {report.metrics['candidate_attempts']}")
print("Mean RAS:", round(report.metrics["mean_ras"], 4))
print("Mean RBO:", round(report.metrics["mean_rbo"], 4))
print("Prediction tolerance:", round(report.metrics["prediction_tolerance"], 4))
```

Observed output:

```text
Assessed: True
Manipulation score: 85
Accepted / Attempts: 9 / 11
Mean RAS: 0.277
Mean RBO: 0.9678
Prediction tolerance: 0.1642
```

Notice how `reg_model` completely ignores `irrelevant_f3`, so perturbing inputs locally leaves `9/11` candidate predictions within `0.1642`, yet `fragile_explainer` swings markedly (`mean_ras = 0.277`) along `irrelevant_f3`, lowering the manipulation score to `85/100`.

---

## Limitations & Recommended Use Cases

- **Recommended use cases**: Screening regression or continuous-probability classification explainers for local susceptibility to non-predictive feature jitter (`f3` sensitivity), regression testing custom surrogates, and comparing attribution rank resilience across explainer configurations.
- **Limitations**:
  - Uses local random sampling, **not** adversarial optimization—cannot certify robustness against targeted attacks.
  - Perturbs features independently inside coordinate box bounds, which may probe off-manifold combinations for correlated features.
  - Because `score` caps penalty at `80`, large-shift differences beyond penalty saturation must be read via `mean_ras` and `mean_rbo`.
