# Tutorials & Cookbook

This page summarizes the four official beginner notebooks under `examples/tutorials/` and provides practical `xai-auditor` v1.0.0 recipes for workflows beyond the {doc}`../getting-started/quickstart`.

`xai-auditor` audits **post-hoc attributions you have already generated**. It does **not** train models or compute explanations for you, and passing diagnostic checks does **not** certify a model or guarantee explanation correctness.

---

## Official Tutorial Notebooks

The four canonical notebooks in `examples/tutorials/` are rendered directly in this documentation (notebook execution is disabled during Sphinx builds; each notebook preserves verified `v1.0.0` outputs):

| Notebook | Dataset & Model | Dependencies | Workflows Covered |
| --- | --- | --- | --- |
| {doc}`01_getting_started` | Telco Customer Churn (`7,043` customers, `30` encoded features), `RandomForestClassifier` | `xai-auditor[shap]==1.0.0`, `scikit-learn`, `pandas` (plus internet for CSV fetch) | Class-1 TreeSHAP slice (`(20, 30, 2)` -> `(20, 30)`), `from_shap()`, `audit_coverage()`, reading an `AuditReport` (`feature_coverage_ratio`, `nan_count`, `inf_count`, `gini_coefficient`, `score=None`). |
| {doc}`02_shap_lime_integration` | Telco Customer Churn (`10` held-out customers, `30` features), `RandomForestClassifier` | `xai-auditor[all]==1.0.0` (`shap`, `lime`, `scikit-learn`, `pandas`) | Generating SHAP (`TreeExplainer`) and LIME (`LimeTabularExplainer` with `discretize_continuous=False`, `num_features=30`) on the same instances, aligning `target_class=1` and `feature_names` via `from_shap()` / `from_lime()`, comparing coverage reports. |
| {doc}`03_individual_audit_dimensions` | Pima Indians Diabetes (`768` records, `8` features, `Outcome`), `RandomForestClassifier` | `xai-auditor[all]==1.0.0` | All six standalone functions in one notebook: `audit_coverage`, `audit_consistency` (SHAP vs. LIME on `20` patients), `audit_fidelity`, `audit_stability`, `audit_manipulation`, and `audit_drift` (`Age < 30` with `129` patients vs. `Age >= 30` with `102` patients). |
| {doc}`04_reporting` | Breast Cancer Wisconsin (`569` samples, `30` features, built into `scikit-learn`), `RandomForestClassifier` | `xai-auditor[shap]==1.0.0`, `scikit-learn` (runs completely offline) | Running `Auditor().run(audits=["coverage", "fidelity", "stability"], ...)` on class-1 SHAP explanations and exporting `to_json()`, `to_html()`, and `to_file()` (`audit_report.json`, `audit_report.html`, `coverage_report.json`). |

For Colab launch steps and dataset prerequisites, see `examples/tutorials/README.md` in the repository.

---

## Dependency Scope for Recipes

- **Core-only recipes** (Recipes 1, 3, 5, and 6): Require only core `xai-auditor` (`numpy` and `scipy`).
- **Ecosystem recipes** (Recipes 2 and 4): Require optional packages—`pip install "xai-auditor[all]"` (or `shap`, `lime`, `scikit-learn`, and `pandas` individually). See {doc}`../getting-started/installation`.

---

## Recipe 1: Preparing & Validating `ExplanationBatch` Objects

*Core dependencies only.*

{class}`~xai_auditor.ExplanationBatch` enforces shape, feature-name, `target_class`, and mask validation at construction time, copies input arrays into read-only buffers, and permits `NaN`/`Inf` entries so {func}`~xai_auditor.audit_coverage` can quantify broken attributions while perturbation audits reject them early with {exc}`~xai_auditor.NumericalIntegrityError`:

```python
import numpy as np
from xai_auditor import (
    ExplanationBatch,
    NumericalIntegrityError,
    ShapeMismatchError,
    ValidationError,
    audit_coverage,
    audit_fidelity,
)

# 1. Catch structural / metadata errors early
try:
    ExplanationBatch(np.ones((3, 4)), feature_names=["a", "b"])
except ShapeMismatchError as exc:
    print("Caught feature mismatch:", exc)

try:
    ExplanationBatch(np.ones((3, 4)), target_class=True)  # booleans rejected
except ValidationError as exc:
    print("Caught boolean target_class:", exc)

# 2. Batch with NaN constructs cleanly so coverage can diagnose it
broken = ExplanationBatch(
    values=np.array([[0.6, np.nan, 0.1], [0.4, -0.2, 0.3]]),
    feature_names=["age", "income", "tenure"],
    explainer_name="shap",
)
cov = audit_coverage(broken)
print("Coverage assessed:", cov.is_assessed, "| FCR:", cov.metrics["feature_coverage_ratio"])

# 3. Interactive perturbation audits reject non-finite evaluated attributions
X_bg = np.array([[1.0, 2.0, 3.0], [2.0, 3.0, 4.0]])
try:
    audit_fidelity(broken, model=lambda X: np.asarray(X)[:, 0], background_data=X_bg)
except NumericalIntegrityError as exc:
    print("Caught fidelity non-finite error:", exc)
```

Observed output:

```text
Caught feature mismatch: Feature names count (2) does not match attribution feature dimension (4).
Caught boolean target_class: target_class must be a non-negative integer or None, got bool.
Coverage assessed: True | FCR: 0.8333333333333334
Caught fidelity non-finite error: ExplanationBatch contains non-finite attribution values in evaluated entries (1 NaN, 0 Inf).
```

See {doc}`../user-guide/data-model-and-ingestion` for full validation rules.

---

## Recipe 2: Multiclass SHAP & Sparse LIME (`evaluated_mask`) Ingestion

*Requires optional `shap`, `lime`, and `scikit-learn` (`pip install "xai-auditor[all]"`).*

For multiclass classifiers (`n_classes > 2`) or binary classifiers producing two class columns, both {func}`~xai_auditor.from_shap` and {func}`~xai_auditor.from_lime` require an explicit `target_class`—neither silently defaults to class `0`. When LIME selects `num_features < n_features`, `from_lime` creates a sparse `ExplanationBatch` (`is_sparse=True`) so unevaluated features are tracked in `evaluated_mask` rather than misread as genuine zero attributions:

```python
import numpy as np
import shap
from lime.lime_tabular import LimeTabularExplainer
from sklearn.linear_model import LogisticRegression
from xai_auditor import Auditor, ValidationError, from_lime, from_shap

rng = np.random.default_rng(19)
feature_names = ["x0", "x1", "x2", "x3"]
X_bg = rng.normal(size=(36, 4))
logits = np.column_stack([
    -X_bg[:, 0] + 0.3 * X_bg[:, 1],
    X_bg[:, 1] - 0.2 * X_bg[:, 2],
    X_bg[:, 0] + X_bg[:, 2],
])
model = LogisticRegression(random_state=19).fit(X_bg, np.argmax(logits, axis=1))
X_eval = rng.normal(size=(3, 4))

# Multiclass SHAP (shape: 3, 4, 3)
shap_explainer = shap.Explainer(model.predict_proba, X_bg, feature_names=feature_names, seed=19)
shap_raw = shap_explainer(X_eval)

try:
    from_shap(shap_raw)
except ValidationError as exc:
    print("SHAP requires target_class:", exc)

shap_c2 = from_shap(shap_raw, target_class=2)

# Sparse multiclass LIME (2 of 4 features evaluated per instance)
lime_explainer = LimeTabularExplainer(
    X_bg, feature_names=feature_names, class_names=["c0", "c1", "c2"], random_state=19
)
lime_exps = [
    lime_explainer.explain_instance(row, model.predict_proba, num_features=2, labels=(0, 1, 2), num_samples=100)
    for row in X_eval
]
lime_c2 = from_lime(lime_exps, feature_names=feature_names, target_class=2)
print("LIME is_sparse:", lime_c2.is_sparse, "| per-row evaluated:", lime_c2.evaluated_mask.sum(axis=1).tolist())

# Audit sparse LIME across coverage, consistency vs SHAP, and fidelity
res = Auditor().run(
    audits=["coverage", "consistency", "fidelity"],
    batch=lime_c2,
    batches=[lime_c2, shap_c2],
    model=model,
    background_data=X_bg,
    evaluation_data=X_eval,
    target_class=2,
    config={"fidelity": {"k_steps": 4, "samples_per_step": 6, "random_state": 19}},
)
print("Coverage evaluated entries:", res.get_report("coverage").metrics["total_evaluated_entries"])
print("Fidelity executed k_steps:", res.get_report("fidelity").metrics["k_steps"])
```

Observed output:

```text
SHAP requires target_class: Multiclass SHAP explanation detected with 3-dimensional shape (n_instances=3, n_features=4, n_classes=3). You must explicitly provide target_class (e.g. target_class=1) to select the evaluated class slice. Implicitly defaulting to class index 0 is disallowed to prevent silent evaluation errors.
LIME is_sparse: True | per-row evaluated: [2, 2, 2]
Coverage evaluated entries: 6
Fidelity executed k_steps: 2
```

Notice how `fidelity` automatically caps `k_steps` (`4` requested -> `2` executed) to match the two evaluated features per instance in `lime_c2`.

---

## Recipe 3: Handling Unevaluated Features in Custom Sparse Pipelines

*Core dependencies only.*

Even without LIME, custom local explainers or feature-screening rules can pass an explicit boolean `evaluated_mask` into `ExplanationBatch`:

- {func}`~xai_auditor.audit_coverage` scores FCR, `NaN`/`Inf`, degeneracy, and Gini only over entries where `evaluated_mask == True`.
- {func}`~xai_auditor.audit_consistency` evaluates each instance over the **intersection** of evaluated features across all compared batches.
- {func}`~xai_auditor.audit_drift` computes per-feature PSI and Wasserstein metrics over evaluated values (`min_samples` checked per feature), while returning `multivariate_energy_distance = None` if fewer than `min_samples` rows have all features simultaneously evaluated.

```python
import numpy as np
from xai_auditor import ExplanationBatch, audit_consistency, audit_coverage, audit_drift

features = ["age", "income", "utilization", "tenure"]
sparse_ref = ExplanationBatch(
    values=np.array([
        [0.50, -0.20, 0.00, 0.00],
        [0.40, 0.00, 0.30, 0.00],
        [0.60, -0.15, 0.00, 0.00],
    ]),
    evaluated_mask=np.array([
        [True, True, False, False],
        [True, False, True, False],
        [True, True, False, False],
    ]),
    feature_names=features,
    explainer_name="sparse_a",
)
dense_b = ExplanationBatch(
    values=np.array([
        [0.45, -0.18, 0.05, 0.01],
        [0.35, -0.05, 0.25, 0.02],
        [0.55, -0.12, 0.03, 0.01],
    ]),
    feature_names=features,
    explainer_name="dense_b",
)

cov = audit_coverage(sparse_ref)
cons = audit_consistency([sparse_ref, dense_b], top_k=2)
drift = audit_drift(sparse_ref, dense_b, n_bins=3, min_samples=2)

print("Evaluated entries:", cov.metrics["total_evaluated_entries"])
print("Mean common features:", cons.metrics["pairwise_results"]["sparse_a_vs_dense_b"]["mean_common_features"])
print("Drift mean_psi:", round(drift.metrics["mean_psi"], 4), "| energy:", drift.metrics["multivariate_energy_distance"])
```

Observed output:

```text
Evaluated entries: 6
Mean common features: 2.0
Drift mean_psi: 0.0578 | energy: None
```

Notice `tenure` was never evaluated in `sparse_ref` (and `utilization` had only `1 < min_samples=2` evaluated row), so `drift` excludes insufficient features from `mean_psi` while reporting `multivariate_energy_distance = None` cleanly.

---

## Recipe 4: Multi-Explainer Comparisons, DataFrames, and Reproducibility

*Requires `pandas` and `scikit-learn` (`pip install "xai-auditor[all]"`).*

Two practices prevent subtle reproducibility and alignment mistakes when comparing explainers:

1. **Always set `random_state` explicitly**: `audit_fidelity` and `audit_manipulation` default to `random_state=42`, whereas **`audit_stability` defaults to `random_state=None`** (unseeded). Set `random_state` explicitly on `Auditor.run(..., random_state=...)` or inside `config` when deterministic regression checks are required.
2. **Pass 3+ batches to unlock Kendall's *W***: `audit_consistency` computes pairwise RBO, Top-*k* Jaccard, and Spearman for 2+ batches, and additionally computes `kendalls_w` once `>= 3` batches are supplied. Passing `pandas.DataFrame` inputs to `background_data` / `evaluation_data` aligns columns by feature name against `batch.feature_names`.

```python
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from xai_auditor import Auditor, ExplanationBatch

rng = np.random.default_rng(7)
cols = ["age", "income", "utilization", "tenure"]
X_bg_df = pd.DataFrame(rng.normal(size=(40, 4)), columns=cols)
y_bg = ((2.0 * X_bg_df["age"] - 1.2 * X_bg_df["income"]) > 0).astype(int)
model = LogisticRegression(random_state=7).fit(X_bg_df.to_numpy(), y_bg)

def model_proba(X):
    arr = X.to_numpy(dtype=float) if hasattr(X, "to_numpy") else np.asarray(X, dtype=float)
    return model.predict_proba(arr)

def make_explainer(scale):
    def _exp(X):
        arr = X.to_numpy(dtype=float) if hasattr(X, "to_numpy") else np.asarray(X, dtype=float)
        return model_proba(arr)[:, 1:2] * (np.array([2.0, -1.2, 0.3, 0.1]) * scale)
    return _exp

X_eval_df = pd.DataFrame(rng.normal(size=(5, 4)), columns=cols)
# Pass DataFrame with columns in reversed order to verify name-based alignment
X_eval_reordered = X_eval_df[list(reversed(cols))]

b1 = ExplanationBatch(make_explainer(1.0)(X_eval_df), feature_names=cols, explainer_name="exp_a")
b2 = ExplanationBatch(make_explainer(0.9)(X_eval_df), feature_names=cols, explainer_name="exp_b")
b3 = ExplanationBatch(make_explainer(1.1)(X_eval_df), feature_names=cols, explainer_name="exp_c")

run1 = Auditor().run(
    audits=["consistency", "stability"],
    batch=b1,
    batches=[b1, b2, b3],
    model=model_proba,
    explainer=make_explainer(1.0),
    background_data=X_bg_df,
    evaluation_data=X_eval_reordered,
    target_class=1,
    random_state=123,
    config={"stability": {"n_perturbations": 4, "n_runs": 2}},
)
run2 = Auditor().run(
    audits=["consistency", "stability"],
    batch=b1,
    batches=[b1, b2, b3],
    model=model_proba,
    explainer=make_explainer(1.0),
    background_data=X_bg_df,
    evaluation_data=X_eval_reordered,
    target_class=1,
    random_state=123,
    config={"stability": {"n_perturbations": 4, "n_runs": 2}},
)

print("Kendall's W:", round(run1.get_report("consistency").metrics["kendalls_w"], 4))
assert run1.get_report("stability").metrics == run2.get_report("stability").metrics
print("Reproducible Lipschitz mean:", round(run1.get_report("stability").metrics["empirical_local_lipschitz_mean"], 4))
```

Observed output:

```text
Kendall's W: 1.0
Reproducible Lipschitz mean: 0.2208
```

---

## Recipe 5: Handling Unassessed Reports, Partial Failures, and Exports

*Core dependencies only.*

A single `Auditor.run()` call can produce assessed reports (`is_assessed=True`), unassessed reports (`is_assessed=False`, status still `"completed"`), and `AuditFailure` records (`"failed"`). Inspect `report.is_assessed` and `result.statuses` explicitly rather than checking `result.all_succeeded` alone:

```python
import json
import numpy as np
from xai_auditor import Auditor, ExplanationBatch

batch_ok = ExplanationBatch(
    values=np.array([[0.6, -0.2, 0.1], [0.4, -0.3, 0.2], [0.5, -0.1, 0.3]]),
    feature_names=["age", "income", "tenure"],
)
# Only 2 rows while drift requests min_samples=5 -> completes cleanly with is_assessed=False
batch_small = ExplanationBatch(
    values=np.array([[0.2, 0.4, -0.1], [0.3, 0.5, -0.2]]),
    feature_names=["age", "income", "tenure"],
)

result = Auditor(fail_fast=False).run(
    audits=["coverage", "drift", "fidelity"],
    batch=batch_ok,
    comparison_batch=batch_small,
    config={"drift": {"min_samples": 5}},
)

print("Statuses:", result.statuses)
print("Drift is_assessed:", result.get_report("drift").is_assessed)
print("Drift findings:", [f.title for f in result.get_report("drift").findings])
print("Fidelity failure:", result.get_failure("fidelity").error_type)

payload = json.loads(result.to_json(indent=2))
print("JSON summary:", payload["summary"])
```

Observed output:

```text
Statuses: {'coverage': 'completed', 'drift': 'completed', 'fidelity': 'failed', 'consistency': 'not_requested', 'stability': 'not_requested', 'manipulation': 'not_requested'}
Drift is_assessed: False
Drift findings: ['Insufficient Data for Attribution Drift Assessment']
Fidelity failure: ValidationError
JSON summary: {'all_succeeded': False, 'partial_success': True, 'requested_count': 3, 'completed_count': 2, 'assessed_count': 1, 'unassessed_count': 1, 'failed_count': 1, 'unexecuted_count': 0, 'not_requested_count': 3}
```

See {doc}`../user-guide/orchestrator` and {doc}`../user-guide/reporting` for `fail_fast=True`, `to_html()`, and `to_file()` details.

---

## Recipe 6: Combining the Six Complementary Audit Dimensions

Because each dimension inspects a distinct failure mode, favorable metrics in one dimension never rule out defects in another:

| Concern Being Investigated | Primary Dimension(s) | What Passing Leaves Unchecked | Detailed Guide |
| --- | --- | --- | --- |
| Missing `NaN`/`Inf` entries, zero vectors, sparse masks | `coverage` | Whether non-zero attributions agree with model behavior or other explainers. | {doc}`../user-guide/audits/coverage` |
| Agreement between SHAP, LIME, or explainer configs | `consistency` | Two explainers can agree closely while both are unfaithful to the model. | {doc}`../user-guide/audits/consistency` |
| Whether top-attributed features drive continuous predictions | `fidelity` | Off-manifold marginal replacement behavior on correlated features; explainer stability. | {doc}`../user-guide/audits/fidelity` |
| Sensitivity to bounded noise & stochastic sampling variance | `stability` | Stability can come from a constant/insensitive explainer with poor fidelity. | {doc}`../user-guide/audits/stability` |
| Large attribution shifts despite unchanged predictions | `manipulation` | Non-exhaustive random search; does not certify resistance to optimization attacks. | {doc}`../user-guide/audits/manipulation` |
| Production vs. baseline attribution distribution shifts | `drift` | Confounds input covariate shift, model retraining, and explainer parameter changes. | {doc}`../user-guide/audits/drift` |

Review {doc}`../user-guide/audit-dimensions` and {doc}`../user-guide/limitations-and-scope` before interpreting metrics across model risk workflows.
