# `xai-auditor` v1.0.0 Documentation

**Quantitative Explainability Auditing and Model Risk Management for Machine Learning**

`xai-auditor` is a Python library and command-line tool for quantitatively auditing post-hoc feature attributions—including native **SHAP** and **LIME** explanations—across six independent diagnostic dimensions.

`xai-auditor` does **not** generate explanations itself and does **not** provide built-in models or explainers. Instead, it takes attribution matrices you already generated (or native SHAP/LIME outputs via {func}`~xai_auditor.from_shap` and {func}`~xai_auditor.from_lime`), validates them in an immutable {class}`~xai_auditor.ExplanationBatch`, and runs targeted diagnostics through standalone audit functions or the unified {class}`~xai_auditor.Auditor` orchestrator.

---

## Why Audit Post-Hoc Explanations?

Feature attribution libraries such as SHAP and LIME return numerical arrays or sparse rule weights, but standard explanation calls rarely check whether those outputs are complete, consistent, or reliable:

- **Silent numerical and structural defects**: Attribution matrices can contain `NaN` or `Inf` values or collapse to all-zero vectors, while sparse explainers such as LIME omit unevaluated features from their output dictionaries rather than assigning them genuine zero weights.
- **Explainer disagreement**: Different post-hoc explainers—or different hyperparameter configurations of the same explainer—can rank features inconsistently for identical instances.
- **Unfaithful attributions**: High-magnitude attributions may fail to reflect which features actually drive the underlying model's continuous predictions or may contradict their reported attribution sign when perturbed.
- **Instability and sampling noise**: Small, bounded input perturbations or repeated Monte Carlo evaluations of a stochastic explainer on unchanged inputs can alter attribution vectors substantially.
- **Susceptibility to manipulation**: Prediction-invariant input perturbations can produce large attribution shifts or rank changes without meaningfully changing model outputs.
- **Distributional drift**: Attribution behavior across production cohorts or time windows can shift even before an upstream data pipeline fails.

`xai-auditor` separates each concern into an explicit diagnostic dimension with documented preconditions, explicit missingness handling, and inspectable {class}`~xai_auditor.Finding` records.

---

## The Six Audit Dimensions

Each dimension is implemented as an independent function in `xai_auditor` and can be run individually or coordinated through {class}`~xai_auditor.Auditor`:

| Dimension | Function | Required Inputs | Primary Metrics | `AuditReport.score` |
| --- | --- | --- | --- | --- |
| **Coverage** | {func}`~xai_auditor.audit_coverage` | `batch` | Feature Coverage Ratio (FCR), `NaN`/`Inf` counts, degeneracy rate, mean Gini sparsity | `None` |
| **Consistency** | {func}`~xai_auditor.audit_consistency` | `batches` (>= 2) | Rank-Biased Overlap (RBO), Top-*k* Jaccard, Spearman, Kendall's *W* (3+ batches), Top-1 dominance | `None` |
| **Fidelity** | {func}`~xai_auditor.audit_fidelity` | `batch`, `model`, `background_data` (+ `evaluation_data`) | AOPC Deletion, AOPC Insertion, Soft Monotonicity Violation Rate | `None` |
| **Stability** | {func}`~xai_auditor.audit_stability` | `batch`, `model`, `explainer`, `background_data` (+ `evaluation_data`) | Empirical Local Lipschitz Sensitivity, Explainer Sampling Variance | `None` |
| **Manipulation** | {func}`~xai_auditor.audit_manipulation` | `batch`, `model`, `explainer`, `background_data` (+ `evaluation_data`) | Mean Relative Attribution Shift (RAS), Mean Prediction-Invariant RBO, 0–100 score | `0`–`100` (or `None`) |
| **Drift** | {func}`~xai_auditor.audit_drift` | `reference_batch`, `comparison_batch` | Reference-anchored PSI, 1D Wasserstein-1, standardized Wasserstein, Energy Distance (diagnostic), ranking shift | `None` |

- **Static / file-based dimensions** (`coverage`, `consistency`, `drift`): Operate solely on {class}`~xai_auditor.ExplanationBatch` objects and are supported in both the Python API and the `xai-auditor` CLI (for `.csv`, `.npy`, and `.npz` inputs).
- **Interactive dimensions** (`fidelity`, `stability`, `manipulation`): Evaluate perturbations against live model and/or explainer callables in Python and are available exclusively through the Python API.

---

## Diagnostic Scope and Non-Guarantees

```{note}
**Diagnostic Scope and Limitations**

`xai-auditor` is a quantitative diagnostic toolkit for inspecting post-hoc feature attributions. Keep the following design boundaries in mind when interpreting results:

1. **No composite trust score**: Five of the six dimensions (`coverage`, `consistency`, `fidelity`, `stability`, and `drift`) intentionally leave `AuditReport.score` as `None`. Only {func}`~xai_auditor.audit_manipulation` computes an integer `0`–`100` score (and returns `score=None` when no valid prediction-invariant comparison exists). {meth}`Auditor.run() <xai_auditor.Auditor.run>` preserves each dimension's {class}`~xai_auditor.AuditReport` verbatim and does **not** synthesize an overall score across dimensions.
2. **Unassessed vs. failed executions**: Individual dimensions set `is_assessed=False` when preconditions for computing a metric are not met (for example, zero accepted prediction-invariant perturbations in manipulation or zero evaluated features in coverage), while invalid inputs or runtime model errors in {meth}`Auditor.run() <xai_auditor.Auditor.run>` are captured transparently in {class}`~xai_auditor.AuditFailure` records.
3. **No explanation generation**: You must supply attributions from your own explainer (such as SHAP, LIME, or a custom callable).
4. **No certification or trustworthiness guarantee**: Completing audits or observing zero `CRITICAL`/`HIGH` findings does **not** constitute regulatory certification, compliance approval, or a guarantee that either a model or its explanations are trustworthy.
```

---

## Quick Installation

Install the core library and file-based CLI (`numpy >= 1.20.0`, `scipy >= 1.7.0`) from [PyPI](https://pypi.org/project/xai-auditor/):

```bash
pip install xai-auditor
```

Install optional extras for native SHAP, LIME, scikit-learn, and pandas integration:

```bash
pip install "xai-auditor[shap]"
pip install "xai-auditor[lime]"
pip install "xai-auditor[all]"
```

See {doc}`getting-started/installation` for version requirements, dependency details, verification checks, and troubleshooting.

---

## Where to Go Next

- **New to `xai-auditor`?** Start with {doc}`getting-started/installation` and the runnable walkthrough in {doc}`getting-started/quickstart`.
- **Working with SHAP, LIME, or custom arrays?** Read {doc}`user-guide/data-model-and-ingestion` for {class}`~xai_auditor.ExplanationBatch`, {func}`~xai_auditor.from_shap`, {func}`~xai_auditor.from_lime`, and `evaluated_mask` semantics.
- **Running multi-dimension audits & exports?** Browse {doc}`user-guide/audit-dimensions`, {doc}`user-guide/orchestrator`, {doc}`user-guide/reporting`, and {doc}`user-guide/cli`.
- **Prefer end-to-end notebooks?** Explore {doc}`tutorials/index` (rendered directly from `examples/tutorials/` in the repository).
- **Looking up exact signatures?** Check the {doc}`api/index`.

- **Source repository**: <https://github.com/cleanpigg/xai-auditor>
- **PyPI package**: <https://pypi.org/project/xai-auditor/>
- **License**: Apache-2.0

```{toctree}
:maxdepth: 2
:caption: Getting Started

getting-started/installation
getting-started/quickstart
```

```{toctree}
:maxdepth: 2
:caption: User Guide

user-guide/data-model-and-ingestion
user-guide/audit-dimensions
user-guide/orchestrator
user-guide/reporting
user-guide/cli
user-guide/limitations-and-scope
```

```{toctree}
:maxdepth: 2
:caption: Tutorials

tutorials/index
```

```{toctree}
:maxdepth: 2
:caption: API Reference

api/index
```

```{toctree}
:maxdepth: 1
:caption: Project Information

changelog-and-contributing
```
