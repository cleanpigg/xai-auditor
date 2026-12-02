# xai-auditor

**Quantitative Explainability Auditing and Model Risk Management for Machine Learning**

`xai-auditor` is a Python library for auditing post-hoc Explainable AI (XAI) feature attributions—including native **SHAP** and **LIME** explanations—across six quantitative dimensions of model risk management:

- **Operational Coverage (`coverage`)**: Evaluates feature coverage ratio (FCR), numerical integrity (`NaN`/`Inf` counts in evaluated entries), degenerate all-zero attribution rows, and Gini sparsity across evaluated attributions.
- **Cross-Method Consistency (`consistency`)**: Evaluates ranking agreement across two or more `ExplanationBatch` objects using Rank-Biased Overlap (RBO), Top-*k* Jaccard similarity, Spearman rank correlation, Kendall's *W* concordance (when comparing 3 or more batches), and Top-1 feature dominance agreement.
- **Empirical Fidelity (`fidelity`)**: Evaluates AOPC deletion, AOPC insertion, and signed soft monotonicity violation rates by perturbing top-attributed features against empirical background samples.
- **Local Stability (`stability`)**: Evaluates Empirical Local Lipschitz Sensitivity under bounded input perturbations and Explainer Sampling Variance across repeated explainer runs on unchanged inputs.
- **Manipulation Resistance (`manipulation`)**: Evaluates susceptibility to explanation shifts under prediction-invariant input perturbations using Relative Attribution Shift (RAS), Prediction-Invariant RBO, and a bounded 0–100 manipulation score.
- **Distributional Drift (`drift`)**: Evaluates attribution distribution shift between a reference and comparison `ExplanationBatch` via reference-anchored Population Stability Index (PSI), 1D Wasserstein-1 distance, reference-standardized Wasserstein distance, multivariate Energy Distance (diagnostic), and global feature-importance ranking shift.

## Scope & Limitations

- **Composite scoring**: Five auditors (`coverage`, `consistency`, `fidelity`, `stability`, `drift`) deliberately leave `AuditReport.score` as `None` (composite scoring deferred unless empirically calibrated). Only `audit_manipulation` computes a numerical 0–100 `score` (and returns `score=None` when no valid prediction-invariant comparison is available).
- **No overall trust score or certification**: `Auditor.run()` aggregates individual `AuditReport` objects and `AuditFailure` records into an `AuditRunResult` without inventing a combined trust score. Passing audits does not constitute regulatory certification or guarantee model trustworthiness.
- **CLI scope**: The `xai-auditor` command-line interface executes only static, file-based audits (`coverage`, `consistency`, `drift`) on saved attribution matrices. Interactive audits requiring live models or explainers (`fidelity`, `stability`, `manipulation`) are available exclusively via the Python API.

## Requirements & Installation

- **Python**: `>= 3.9`
- **Core runtime dependencies**: `numpy >= 1.20.0`, `scipy >= 1.7.0`
- **Optional dependencies**: `shap >= 0.40.0`, `lime >= 0.2.0`, `scikit-learn >= 1.0.0`, `pandas >= 1.3.0`

```bash
# Core library and file-based CLI (numpy + scipy only)
pip install xai-auditor

# With optional SHAP or LIME ingestion support
pip install "xai-auditor[shap]"
pip install "xai-auditor[lime]"

# With all optional explanation, modeling, and DataFrame libraries
pip install "xai-auditor[all]"

# Including test dependencies
pip install "xai-auditor[test]"
```

## Quick Start

```python
import numpy as np
from xai_auditor import Auditor, ExplanationBatch

feature_names = ["age", "income", "utilization", "tenure"]

batch_shap = ExplanationBatch(
    values=np.array([
        [0.42, -0.31, 0.18, 0.05],
        [0.39, -0.25, 0.21, -0.02],
        [0.51, -0.28, 0.14, 0.04],
    ]),
    feature_names=feature_names,
    explainer_name="shap",
)

batch_lime = ExplanationBatch(
    values=np.array([
        [0.38, -0.29, 0.15, 0.02],
        [0.35, -0.22, 0.19, -0.01],
        [0.48, -0.24, 0.11, 0.03],
    ]),
    feature_names=feature_names,
    explainer_name="lime",
)

result = Auditor().run(
    audits=["coverage", "consistency"],
    batch=batch_shap,
    batches=[batch_shap, batch_lime],
)

# Human-readable terminal summary
print(result)

# Generate standalone offline HTML or RFC 8259 JSON
html_report = result.to_html()
json_report = result.to_json()

# Export to file (infers .html / .htm / .json)
result.to_file("audit_report.html")
result.to_file("audit_report.json")
```

## Native SHAP & LIME Ingestion

Use `from_shap()` and `from_lime()` (also exported at package top level) to convert native explainer outputs into immutable `ExplanationBatch` objects:

### SHAP (`from_shap`)

`from_shap(explanation, target_class=None, feature_names=None, metadata=None)` accepts a `shap.Explanation` object or a 2D/3D NumPy array. For 3D multiclass attributions `(n_instances, n_features, n_classes)`, `target_class` is mandatory and never defaults silently to class `0`.

```python
import numpy as np
import shap
from xai_auditor import audit_coverage, from_shap

X = np.array([
    [1.0, 2.0, 0.5],
    [2.0, 1.0, 1.5],
    [0.5, 3.0, 2.0],
])
shap_exp = shap.Explanation(
    values=np.array([
        [0.4, -0.2, 0.1],
        [0.3, -0.1, 0.2],
        [0.5, -0.3, 0.0],
    ]),
    base_values=np.array([0.5, 0.5, 0.5]),
    data=X,
    feature_names=["f0", "f1", "f2"],
)

batch = from_shap(shap_exp)
report = audit_coverage(batch)
print(report)
```

For multiclass SHAP arrays (`shap_exp.values.ndim == 3`), pass the class index explicitly:

```python
import numpy as np
import shap
from xai_auditor import from_shap

shap_exp_3d = shap.Explanation(
    values=np.random.default_rng(42).normal(size=(3, 4, 3)),
    feature_names=["f0", "f1", "f2", "f3"],
)
batch_class1 = from_shap(shap_exp_3d, target_class=1)
assert batch_class1.target_class == 1
```

### LIME (`from_lime`)

`from_lime(explanations, feature_names, target_class=None, metadata=None)` accepts a single LIME explanation or a sequence of LIME explanations along with canonical `feature_names`. It constructs a boolean `evaluated_mask` so features outside a sparse surrogate subset are tracked as intentionally unevaluated rather than treated as zero attributions. When a LIME explanation contains multiple available labels, `target_class` is mandatory.

```python
import numpy as np
from lime.lime_tabular import LimeTabularExplainer
from sklearn.linear_model import LogisticRegression
from xai_auditor import audit_coverage, from_lime

rng = np.random.default_rng(42)
X_train = rng.normal(size=(40, 4))
y_train = (X_train[:, 0] - 0.5 * X_train[:, 1] > 0).astype(int)
model = LogisticRegression(random_state=42).fit(X_train, y_train)

feature_names = ["f0", "f1", "f2", "f3"]
explainer = LimeTabularExplainer(
    X_train,
    feature_names=feature_names,
    mode="classification",
    random_state=42,
)
explanations = [
    explainer.explain_instance(X_train[i], model.predict_proba, num_features=2, labels=(1,))
    for i in range(3)
]

lime_batch = from_lime(explanations, feature_names=feature_names, target_class=1)
report = audit_coverage(lime_batch)
assert lime_batch.is_sparse
```

## Full Six-Dimension Orchestrator Example

```python
import numpy as np
from sklearn.linear_model import LogisticRegression
from xai_auditor import Auditor, ExplanationBatch

rng = np.random.default_rng(42)
feature_names = ["x0", "x1", "x2", "x3"]
X_bg = rng.normal(size=(40, 4))
y_bg = (2.0 * X_bg[:, 0] - 1.2 * X_bg[:, 1] > 0).astype(int)
model = LogisticRegression(random_state=42).fit(X_bg, y_bg)

def surrogate_explainer(X: np.ndarray) -> np.ndarray:
    probs = model.predict_proba(np.asarray(X, dtype=np.float64))[:, 1]
    return probs[:, None] * np.array([2.0, -1.2, 0.3, 0.1])

X_eval = rng.normal(size=(6, 4))
X_comp = rng.normal(loc=0.8, scale=1.2, size=(10, 4))

batch_eval = ExplanationBatch(surrogate_explainer(X_eval), feature_names=feature_names, explainer_name="primary")
batch_alt = ExplanationBatch(surrogate_explainer(X_eval) * 0.9, feature_names=feature_names, explainer_name="secondary")
batch_comp = ExplanationBatch(surrogate_explainer(X_comp), feature_names=feature_names, explainer_name="primary")

result = Auditor(fail_fast=False).run(
    audits="all",
    batch=batch_eval,
    batches=[batch_eval, batch_alt],
    comparison_batch=batch_comp,
    model=model,
    explainer=surrogate_explainer,
    background_data=X_bg,
    evaluation_data=X_eval,
    config={
        "fidelity": {"k_steps": 3, "samples_per_step": 8, "random_state": 42},
        "stability": {"n_perturbations": 4, "n_runs": 3, "random_state": 42},
        "manipulation": {"n_candidates": 15, "max_accepted": 2, "random_state": 42},
    },
)

assert result.all_succeeded
print(result.completed_audits)
print(result.get_report("manipulation").score)
```

## Public Python API Reference

All primary classes, functions, and exceptions are exported directly from `xai_auditor`:

- **Core data & ingestion**:
  - `ExplanationBatch(values, feature_names=None, explainer_name="custom", target_class=None, evaluated_mask=None, metadata=None)`
  - `from_shap(explanation, target_class=None, feature_names=None, metadata=None)`
  - `from_lime(explanations, feature_names, target_class=None, metadata=None)`
- **Orchestrator**:
  - `Auditor(audits=None, config=None, fail_fast=False, metadata=None)` with `.run(...) -> AuditRunResult`
- **Standalone audit functions**:
  - `audit_coverage(batch, zero_threshold=1e-12, metadata=None) -> AuditReport`
  - `audit_consistency(batches, top_k=5, rbo_p=0.9, metadata=None) -> AuditReport`
  - `audit_fidelity(batch, model, background_data, k_steps=10, samples_per_step=20, target_class=None, evaluation_data=None, random_state=42, metadata=None, **kwargs) -> AuditReport`
  - `audit_stability(batch, model, explainer, background_data, perturbation_radius=0.02, n_perturbations=10, n_runs=5, random_state=None, evaluation_data=None, target_class=None, categorical_features=None, metadata=None, **kwargs) -> AuditReport`
  - `audit_manipulation(batch, model, explainer, background_data, n_candidates=50, max_accepted=3, perturbation_radius=0.05, target_class=None, evaluation_data=None, y=None, task=None, rbo_p=0.9, zero_threshold=1e-12, categorical_features=None, random_state=42, metadata=None, **kwargs) -> AuditReport`
  - `audit_drift(reference_batch, comparison_batch, n_bins=10, eps=1e-4, min_samples=2, zero_threshold=1e-12, metadata=None) -> AuditReport`
- **Results & reporting**:
  - `AuditRunResult`: exposes `.reports`, `.failures`, `.requested_audits`, `.completed_audits`, `.failed_audits`, `.unexecuted_audits`, `.not_requested_audits`, `.statuses`, `.all_succeeded`, `.partial_success`, `.get_report(dimension)`, `.get_failure(dimension)`, `.to_html(*, title=None)`, `.to_json(*, indent=2)`, `.to_file(path)`, and `__str__()`.
  - `AuditReport`: exposes `.dimension`, `.metrics`, `.findings`, `.is_assessed`, `.score`, `.metadata`, `.to_html(*, title=None)`, `.to_json(*, indent=2)`, `.to_file(path)`, and `__str__()`.
  - `AuditFailure`, `Finding`, `Severity` (`CRITICAL`, `HIGH`, `MEDIUM`, `LOW`, `INFO`).
- **Exceptions**:
  - `XAIAuditorError` (base)
    - `ValidationError` -> `ShapeMismatchError`, `NumericalIntegrityError`
    - `ConfigurationError`
    - `AuditExecutionError`

## Command-Line Interface (CLI)

The `xai-auditor` CLI (also runnable via `python -m xai_auditor`) supports the three file-based audits that operate directly on saved attribution matrices: `coverage`, `consistency`, and `drift`.

> Audits requiring live model or explainer callables (`fidelity`, `stability`, `manipulation`) are available exclusively through the Python `Auditor` API or standalone `audit_*` functions.

### `run` Options

- `--batch PATH`: Primary attribution file (`.csv`, `.npy`, `.npz`) for `coverage` and `drift` reference.
- `--comparison PATH`: Comparison attribution file (`.csv`, `.npy`, `.npz`) for `drift` (requires `--batch`).
- `--batches PATH [PATH ...]`: Two or more attribution files (`.csv`, `.npy`, `.npz`) for `consistency` auditing (repeatable).
- `--mask PATH`: Optional external evaluated-mask file (`.csv` or `.npy`) applied to `--batch`. Cannot be combined with an `.npz` file that already embeds `evaluated_mask`.
- `--feature-names NAMES`: Comma-separated feature names overriding embedded/default names when length matches.
- `--target-class INT`: Non-negative integer `target_class` attached to loaded batches (must not conflict with an embedded NPZ `target_class`).
- `-a, --audits AUDIT [AUDIT ...]`: Audits to run from `{coverage, consistency, drift}` (supports space- or comma-separated names). Inferred from supplied inputs when omitted (`--batch` -> `coverage`; `--batch` + `--comparison` -> `coverage`, `drift`; `--batches` -> `consistency`).
- `--fail-fast`: Stop executing subsequent requested audits after the first failure.
- `-o, --output PATH`: Save report to `.html`, `.htm`, or `.json`.
- `--json`: Print RFC 8259 JSON report to stdout instead of the human-readable console summary.
- `--version`, `--help`: Show version (`xai-auditor 1.0.0`) or help text.

### Examples

```bash
# Check version or command help
xai-auditor --version
xai-auditor run --help

# Coverage audit on a single CSV or NPY/NPZ batch
xai-auditor run --batch explanations.csv

# Coverage with external boolean mask and explicit feature names on NPY
xai-auditor run --batch attrs.npy --mask mask.npy --feature-names age,income,tenure

# Cross-explainer consistency across two or more files
xai-auditor run --batches shap_attrs.npz lime_attrs.npz

# Coverage + drift between reference and comparison batches, saving HTML
xai-auditor run --batch reference.csv --comparison comparison.csv --output report.html

# Print JSON to stdout while also saving HTML to a file
xai-auditor run --batch reference.csv --comparison comparison.csv --json --output report.html
```

### Supported Input Formats & Exit Codes

- **CSV (`.csv`)**: Header row of unique feature names followed by numeric attribution rows (`NaN`/`Inf` allowed; empty cells rejected).
- **NPY (`.npy`)**: Non-empty 2D numeric NumPy array (`allow_pickle=False`). Supports `--feature-names` and `--mask`.
- **NPZ (`.npz`)**: Safe NumPy archive (`allow_pickle=False`) with required `values` (2D numeric array) and optional `evaluated_mask` (2D bool or 0/1 integer), `feature_names` (1D string array), `explainer_name` (scalar string), and `target_class` (scalar non-negative integer).

**Exit codes**:
- `0`: All requested audits completed successfully.
- `1`: One or more requested audits failed during execution (`AuditFailure` recorded).
- `2`: Invalid CLI arguments, missing subcommand, or file/input validation error.

## License

Declared in package metadata as `Apache-2.0`.
