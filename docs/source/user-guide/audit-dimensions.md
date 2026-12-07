# Audit Dimensions

`xai-auditor` evaluates **post-hoc feature attributions** across six independent diagnostic dimensions. It does not generate explanations, train models, establish causal feature effects, or certify regulatory compliance; instead, each dimension answers a focused empirical question about an already-generated {class}`~xai_auditor.ExplanationBatch` (or pair/sequence of batches) and, where interactive probing is required, a live model and explainer.

```{toctree}
:maxdepth: 1

audits/coverage
audits/consistency
audits/fidelity
audits/stability
audits/manipulation
audits/drift
```

---

## The Six Diagnostic Dimensions

| Dimension | Function | Core Question Answered | Execution Mode | Primary Inputs | `score` |
| --- | --- | --- | --- | --- | --- |
| {doc}`Coverage <audits/coverage>` | {func}`~xai_auditor.audit_coverage` | Are evaluated attributions finite, non-degenerate, and concentrated or diffuse? | Python & CLI | `batch` | Always `None` |
| {doc}`Consistency <audits/consistency>` | {func}`~xai_auditor.audit_consistency` | Do multiple explainers rank feature importance magnitudes similarly on the same instances? | Python & CLI | `batches` (`>= 2`) | Always `None` |
| {doc}`Fidelity <audits/fidelity>` | {func}`~xai_auditor.audit_fidelity` | Do removing and restoring top-attributed features change model predictions in line with attribution magnitude and sign? | Python API only | `batch`, `model`, `background_data`, `evaluation_data` | Always `None` |
| {doc}`Stability <audits/stability>` | {func}`~xai_auditor.audit_stability` | How sensitive are attributions to small input perturbations and repeated explainer invocations? | Python API only | `batch`, `explainer`, `background_data`, `evaluation_data` (plus `model` for LIME) | Always `None` |
| {doc}`Manipulation <audits/manipulation>` | {func}`~xai_auditor.audit_manipulation` | Do attributions change materially under input perturbations that preserve model predictions? | Python API only | `batch`, `model`, `explainer`, `background_data`, `evaluation_data` (plus `y` for regression) | Bounded `0`–`100` integer, or `None` |
| {doc}`Drift <audits/drift>` | {func}`~xai_auditor.audit_drift` | Have attribution distributions and global importance rankings shifted between a reference batch and a comparison batch? | Python & CLI | `reference_batch`, `comparison_batch` | Always `None` |

---

## Static vs. Interactive Audits

The six dimensions fall into two operational groups based on whether they require live access to model predictions or an explainer:

- **Static attribution audits (`coverage`, `consistency`, `drift`)**: Operate purely on serialized {class}`~xai_auditor.ExplanationBatch` matrices without calling `model` or `explainer`. They can run either in Python (standalone functions or {class}`~xai_auditor.Auditor`) or through the file-based `xai-auditor run` CLI on `.csv`, `.npy`, and `.npz` files.
- **Interactive perturbation audits (`fidelity`, `stability`, `manipulation`)**: Perturb input instances, query live model predictions (`fidelity`, `manipulation`, and LIME `stability`), and/or invoke a live explainer (`stability`, `manipulation`). They run only via the Python API (standalone functions or {class}`~xai_auditor.Auditor`) because the CLI intentionally avoids unpickling arbitrary model or explainer objects.

---

## Scoring Policy and Result Structure

Every standalone audit function returns an immutable {class}`~xai_auditor.AuditReport` containing:

- `dimension` (`str`): Dimension identifier (`"coverage"`, `"consistency"`, `"fidelity"`, `"stability"`, `"manipulation"`, or `"drift"`).
- `metrics` (`Dict[str, Any]`): Raw, per-instance or per-feature, and aggregated quantitative metrics.
- `findings` (`List[Finding]`): Structured {class}`~xai_auditor.Finding` entries tagged with a {class}`~xai_auditor.Severity` (`CRITICAL`, `HIGH`, `MEDIUM`, `LOW`, or `INFO`).
- `is_assessed` (`bool`): `True` when preconditions allowed meaningful quantitative assessment, or `False` when no valid observations were available (for example, all entries masked out or zero accepted prediction-invariant candidates).
- `score` (`Optional[float]`): Optional bounded score.
- `metadata` (`Dict[str, Any]`): Effective audit parameters and context merged with any user-supplied metadata.

```{important}
**Why five dimensions return `score=None` (and there is no composite trust score)**

In `xai-auditor` v1.0.0, **five of the six dimensions (`coverage`, `consistency`, `fidelity`, `stability`, and `drift`) intentionally return `score=None`**. Converting raw metrics such as Gini sparsity, rank correlation, signed AOPC, unnormalized Lipschitz ratios, or unbounded PSI/Wasserstein distances into a single `0`–`100` grade without empirical task-specific calibration creates false comparability across models and datasets.

Only {func}`~xai_auditor.audit_manipulation` computes an integer `0`–`100` `score` from a documented bounded heuristic over Relative Attribution Shift (RAS) and Rank-Biased Overlap (RBO) when valid prediction-invariant comparisons exist (and returns `score=None` otherwise). Likewise, {class}`~xai_auditor.Auditor` never aggregates dimension reports into a composite "explainability score"; inspect `report.metrics`, `report.findings`, and `report.is_assessed` directly.
```

---

## Shared Contracts Across Dimensions

### Sparse `evaluated_mask` Semantics

When an {class}`~xai_auditor.ExplanationBatch` includes `evaluated_mask` (for example from {func}`~xai_auditor.from_lime`), entries with `evaluated_mask[i, j] == False` represent **intentionally unevaluated features, not zero attributions**:

- **Coverage** computes FCR, `NaN`/`Inf` counts, degeneracy rate, and Gini concentration solely over `evaluated_mask == True`.
- **Consistency** intersects finite evaluated features per instance before computing RBO, Top-K Jaccard, Spearman correlation, and Kendall's *W*.
- **Fidelity** sorts and perturbs only finite evaluated features for each instance.
- **Stability & Manipulation** compare baseline and perturbed attributions strictly across commonly evaluated finite features (`orig_mask & pert_mask`).
- **Drift** evaluates per-feature PSI, Wasserstein distance, and non-finite checks only over `evaluated_mask[:, j] == True`, and computes multivariate Energy Distance only over rows where all features are both evaluated and finite.

### Numerical Integrity (`NaN` / `Inf`) Handling

- **Diagnostic handling (`coverage`, `consistency`, `drift`)**: `ExplanationBatch` allows `NaN`/`Inf` at construction so `audit_coverage` can report `CRITICAL` integrity findings and `NaN`/`Inf` counts; `audit_consistency` filters out non-finite entries per instance when building rankings; `audit_drift` excludes non-finite entries and emits a `CRITICAL` finding.
- **Strict rejection (`fidelity`, `stability`, `manipulation`)**: Perturbation audits check evaluated baseline entries up front and raise {exc}`~xai_auditor.NumericalIntegrityError` if any evaluated attribution (or required numeric input/prediction/target) is non-finite.

---

## Standalone Calls vs. `Auditor` Orchestration

Every dimension can be called directly via its standalone `audit_<dimension>(...)` function, or coordinated alongside other dimensions through {class}`~xai_auditor.Auditor`:

- Standalone functions raise exceptions directly ({exc}`~xai_auditor.ValidationError`, {exc}`~xai_auditor.ShapeMismatchError`, {exc}`~xai_auditor.NumericalIntegrityError`).
- `Auditor.run(...)` delegates to the exact same standalone functions without altering their logic, catches expected domain and model/explainer runtime exceptions into {class}`~xai_auditor.AuditFailure` records (unless `fail_fast=True` aborts remaining dimensions), and preserves every completed `AuditReport` verbatim inside {class}`~xai_auditor.AuditRunResult`.

See {doc}`orchestrator` for parameter routing and aliases, and {doc}`reporting` for console, JSON, and HTML export details.
