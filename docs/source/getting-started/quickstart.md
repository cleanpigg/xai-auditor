# Quickstart

This quickstart walks through the core `xai-auditor` v1.0.0 workflow using **core dependencies only** (`xai-auditor`, `numpy`, and `scipy`):

1. Wrap post-hoc attributions in an immutable {class}`~xai_auditor.ExplanationBatch`.
2. Run a standalone audit ({func}`~xai_auditor.audit_coverage`).
3. Coordinate multiple audits with {class}`~xai_auditor.Auditor`.
4. Inspect {class}`~xai_auditor.AuditRunResult` statuses and export reports to console, JSON, and HTML.

For native `shap.Explanation` and `lime.explanation.Explanation` ingestion, see {doc}`../user-guide/data-model-and-ingestion` and {doc}`../tutorials/02_shap_lime_integration`.

---

## 1. Prepare an `ExplanationBatch`

`xai-auditor` audits attribution matrices you have already produced. Construct an {class}`~xai_auditor.ExplanationBatch` from a 2D matrix of shape `(n_instances, n_features)`:

```python
import numpy as np
from xai_auditor import ExplanationBatch

feature_names = ["age", "income", "utilization", "tenure"]

# Attributions from a primary explainer (e.g., SHAP) for 3 instances x 4 features
batch_primary = ExplanationBatch(
    values=np.array([
        [0.42, -0.31, 0.18, 0.05],
        [0.39, -0.25, 0.21, -0.02],
        [0.51, -0.28, 0.14, 0.04],
    ]),
    feature_names=feature_names,
    explainer_name="shap",
    metadata={"dataset": "credit_sample", "split": "validation"},
)

print(batch_primary)
print("Shape:", batch_primary.shape)
print("Feature names:", batch_primary.feature_names)
print("Read-only values array:", not batch_primary.values.flags.writeable)
```

Observed output:

```text
ExplanationBatch(n_instances=3, n_features=4, explainer='shap')
Shape: (3, 4)
Feature names: ('age', 'income', 'utilization', 'tenure')
Read-only values array: True
```

Because {class}`~xai_auditor.ExplanationBatch` copies inputs and locks `.values.flags.writeable = False`, subsequent edits to your original NumPy array cannot alter the audited batch.

---

## 2. Run a Standalone Audit

Every audit dimension exposes a standalone function returning an {class}`~xai_auditor.AuditReport`. Running {func}`~xai_auditor.audit_coverage` checks numerical integrity (`NaN` / `Inf`), Feature Coverage Ratio (FCR), degenerate all-zero attribution rows, and magnitude concentration (Gini coefficient):

```python
from xai_auditor import audit_coverage

coverage_report = audit_coverage(batch_primary)

print("Dimension:", coverage_report.dimension)
print("Assessed:", coverage_report.is_assessed)
print("Score:", coverage_report.score)
print("FCR:", coverage_report.metrics["feature_coverage_ratio"])
print("Degeneracy rate:", coverage_report.metrics["degeneracy_rate"])
print("Mean Gini:", round(coverage_report.metrics["gini_coefficient"], 3))
print("Findings count:", len(coverage_report.findings))
```

Observed output:

```text
Dimension: coverage
Assessed: True
Score: None
FCR: 1.0
Degeneracy rate: 0.0
Mean Gini: 0.351
Findings count: 1
```

Key observations from this report:

- `coverage_report.is_assessed` is `True` because the batch has evaluated entries (`total_evaluated_entries = 12`).
- `coverage_report.score` is `None`. Five of the six dimensions (`coverage`, `consistency`, `fidelity`, `stability`, and `drift`) intentionally set `score=None`; only {func}`~xai_auditor.audit_manipulation` computes a bounded `0`–`100` score when valid prediction-invariant perturbations are accepted.
- `coverage_report.findings` contains 1 `INFO`-level finding (`"Attribution Concentration (Gini Coefficient)"`) summarizing sparsity across the 3 instances without flagging any `CRITICAL` (`NaN`/`Inf`) or `HIGH` (incomplete FCR / all-zero degeneracy) issues.

---

## 3. Coordinate Audits with `Auditor`

Use {class}`~xai_auditor.Auditor` to run one or more dimensions in a single call and collect their reports alongside explicit per-dimension execution statuses. Suppose you also generated attributions for the same 3 instances using a second explainer:

```python
from xai_auditor import Auditor

batch_secondary = ExplanationBatch(
    values=np.array([
        [0.38, -0.29, 0.15, 0.02],
        [0.35, -0.22, 0.19, -0.01],
        [0.48, -0.24, 0.11, 0.03],
    ]),
    feature_names=feature_names,
    explainer_name="lime",
)

auditor = Auditor(fail_fast=False)
result = auditor.run(
    audits=["coverage", "consistency"],
    batch=batch_primary,
    batches=[batch_primary, batch_secondary],
)
```

To run all six dimensions (`audits="all"` or `audits=None`), pass the additional inputs required by `fidelity`, `stability`, `manipulation`, and `drift` (`model`, `explainer`, `background_data`, `evaluation_data`, and `comparison_batch`). When an individual dimension lacks required inputs or raises an expected domain/runtime error (and `fail_fast=False`), {class}`~xai_auditor.Auditor` records an {class}`~xai_auditor.AuditFailure` for that dimension while allowing independent dimensions to finish.

---

## 4. Inspect Results and Export Reports

{meth}`Auditor.run() <xai_auditor.Auditor.run>` returns an immutable {class}`~xai_auditor.AuditRunResult`:

```python
print("All succeeded:", result.all_succeeded)
print("Completed:", result.completed_audits)
print("Not requested:", result.not_requested_audits)
print("Statuses:", result.statuses)

consistency_report = result.get_report("consistency")
assert consistency_report is not None
print("Mean RBO:", consistency_report.metrics["mean_rbo"])
print("Top-1 dominance:", consistency_report.metrics["top_1_dominance_agreement"])

# Human-readable terminal summary
print(result)
```

Observed output (summary values):

```text
All succeeded: True
Completed: ('coverage', 'consistency')
Not requested: ('fidelity', 'stability', 'manipulation', 'drift')
Statuses: {'coverage': 'completed', 'consistency': 'completed', 'fidelity': 'not_requested', 'stability': 'not_requested', 'manipulation': 'not_requested', 'drift': 'not_requested'}
Mean RBO: 0.9999999999999999
Top-1 dominance: 1.0
```

Because both `batch_primary` and `batch_secondary` rank `age` > `income` > `utilization` > `tenure` on all three instances, `mean_rbo` (subject to IEEE 754 floating-point summation) and `top_1_dominance_agreement` are `1.0`. Printing `result` renders a formatted terminal summary covering run status, per-dimension metrics, and finding severities.

You can serialize either a single {class}`~xai_auditor.AuditReport` or the full {class}`~xai_auditor.AuditRunResult` to RFC 8259 JSON or standalone offline HTML:

```python
# In-memory strings
json_text = result.to_json(indent=2)
html_text = result.to_html(title="Credit Model XAI Audit")

# Direct export to disk (infers format from .json, .html, or .htm extension)
result.to_file("audit_report.json")
result.to_file("audit_report.html")
```

Note that `to_json()` sanitizes any non-finite floats (`NaN`, `+inf`, `-inf`) to JSON `null` (`allow_nan=False`) to remain strictly RFC 8259 compliant, and `to_html()` generates a self-contained document with no external network requests.

---

## Complete Minimal Script

Here is the complete self-contained example:

```python
import tempfile
from pathlib import Path
import numpy as np
from xai_auditor import Auditor, ExplanationBatch, audit_coverage

feature_names = ["age", "income", "utilization", "tenure"]

batch_primary = ExplanationBatch(
    values=np.array([
        [0.42, -0.31, 0.18, 0.05],
        [0.39, -0.25, 0.21, -0.02],
        [0.51, -0.28, 0.14, 0.04],
    ]),
    feature_names=feature_names,
    explainer_name="shap",
)

batch_secondary = ExplanationBatch(
    values=np.array([
        [0.38, -0.29, 0.15, 0.02],
        [0.35, -0.22, 0.19, -0.01],
        [0.48, -0.24, 0.11, 0.03],
    ]),
    feature_names=feature_names,
    explainer_name="lime",
)

# Standalone audit
cov_report = audit_coverage(batch_primary)
assert cov_report.is_assessed and cov_report.score is None

# Orchestrated audit across two dimensions
result = Auditor().run(
    audits=["coverage", "consistency"],
    batch=batch_primary,
    batches=[batch_primary, batch_secondary],
)
assert result.all_succeeded

with tempfile.TemporaryDirectory() as tmpdir:
    json_path = result.to_file(Path(tmpdir) / "audit_report.json")
    html_path = result.to_file(Path(tmpdir) / "audit_report.html")
    print("Exported:", json_path.name, html_path.name)
```

---

## Next Steps

- Learn how native SHAP and LIME explanations map into {class}`~xai_auditor.ExplanationBatch`, including 3D multiclass arrays and sparse LIME `evaluated_mask` handling: {doc}`../user-guide/data-model-and-ingestion`.
- Explore all six dimensions and their preconditions: {doc}`../user-guide/audit-dimensions`.
- Work through the interactive tutorial notebooks: {doc}`../tutorials/01_getting_started` and {doc}`../tutorials/02_shap_lime_integration`.
