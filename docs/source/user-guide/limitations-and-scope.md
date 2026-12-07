# Methodological Limitations & Scope

`xai-auditor` is a quantitative diagnostic library for inspecting **post-hoc feature attributions** after they have been generated. Understanding what its six dimensions establish—and what they explicitly do **not** guarantee—is essential for responsible analysis and model risk review.

---

## Core Design Boundaries

### 1. No Composite Trust Score
`xai-auditor` intentionally rejects a single aggregate "explainability score":

- **Five dimensions return `AuditReport.score = None`**: `coverage`, `consistency`, `fidelity`, `stability`, and `drift` expose raw metrics, diagnostic trajectories, and structured {class}`~xai_auditor.Finding` objects instead of uncalibrated 0–100 grades.
- **Only `manipulation` computes an integer score** (`20`–`100` when valid comparisons exist, `None` otherwise), and even that value is documented as a **bounded empirical sampling heuristic** over RAS and RBO.
- **{class}`~xai_auditor.Auditor` never aggregates reports**: {class}`~xai_auditor.AuditRunResult` has no `score` or `overall_score` field; each dimension report is preserved verbatim alongside explicit execution statuses (`completed`, `failed`, `unexecuted`, `not_requested`).

### 2. No Regulatory Certification or Production Assurance
Completing all six audits—or observing zero `CRITICAL` or `HIGH` findings—**does not** constitute regulatory compliance, legal assurance, fairness certification, or proof that a model or explainer is fit for deployment. Audit metrics measure specific empirical properties under chosen inputs, background samples, perturbation scales, and tolerances, and must be interpreted alongside domain expertise, predictive performance validation, fairness testing, and governance review.

### 3. Auditing Explanations vs. Generating Explanations
`xai-auditor` **does not train models or compute post-hoc explanations on your behalf**. You supply an {class}`~xai_auditor.ExplanationBatch` created from your own explainer (or wrapped via {func}`~xai_auditor.from_shap` / {func}`~xai_auditor.from_lime`).

In interactive perturbation audits (`fidelity`, `stability`, `manipulation`), the package assumes `batch` genuinely matches `evaluation_data`, `model`, `explainer`, and `target_class`. Passing baseline attributions computed from a different model, data slice, or class produces meaningless comparisons because perturbed probes compare against `batch.values[i]`.

---

## Summary of Per-Dimension Limitations

For exact formulas, parameters, and metric caveats, see each dimension's dedicated guide:

| Dimension | What It Measures | Key Blind Spots & Methodological Limits | Detailed Guide |
| --- | --- | --- | --- |
| **Coverage** | Numerical finiteness (`FCR`), all-zero degeneracy, magnitude concentration (`Gini`) | Ignores signs, model behavior, and ground-truth drivers; uniform non-zero and all-zero vectors both give `Gini = 0.0`. | {doc}`audits/coverage` |
| **Consistency** | Rank concordance (`RBO`, Top-K Jaccard, Spearman, Kendall's *W*, Top-1) across explainers | Ranks `|a|` magnitudes only (ignores `+`/`-` sign inversions and scale); two explainers can agree completely while both are unfaithful. | {doc}`audits/consistency` |
| **Fidelity** | Marginal feature deletion/insertion AOPC and signed directional monotonicity | Marginal replacement breaks feature correlations; signed AOPC can be negative or cancel across instances/steps; `0.15` monotonicity threshold is uncalibrated. | {doc}`audits/fidelity` |
| **Stability** | Empirical local Lipschitz sensitivity and unchanged-input sampling variance | Lipschitz ratio is unnormalized and sensitive to attribution output scale; box clipping `[min, max]` breaks feature correlations; defaults to `random_state=None`. | {doc}`audits/stability` |
| **Manipulation** | Attribution/rank shifts under prediction-invariant local random perturbations | Local random sampling is not an exhaustive or adversarial worst-case attack search; `score` saturates penalty at `80` (floor `20`). | {doc}`audits/manipulation` |
| **Drift** | Reference-anchored PSI, 1D/standardized Wasserstein, square-root Energy Distance, global ranking shift | Measures explanation shift (confounding covariate, model, and explainer changes); Energy Distance unavailable on sparse masks; no built-in PSI alert thresholds. | {doc}`audits/drift` |

---

## Cross-Cutting Technical Dependencies & Assumptions

### Marginal Sampling and Feature Correlations
None of the perturbation-based dimensions estimate a conditional generative model or joint causal graph:

- **{doc}`Fidelity <audits/fidelity>`** independently swaps columns from `background_data` rows (interventional marginal replacement). When tabular features are strongly collinear, out-of-distribution combinations can cause non-linear models to emit erratic predictions that reflect off-manifold extrapolation rather than genuine explainer unfaithfulness.
- **{doc}`Stability <audits/stability>` and {doc}`Manipulation <audits/manipulation>`** add independent coordinate-wise Gaussian jitter and clamp each numerical feature independently to `[feat_mins[j], feat_maxs[j]]`, which likewise disregards joint feature dependencies.

### Background Data Quality, Target Selection, and Categorical Detection
- **Background numerical integrity**: `audit_stability` and `audit_manipulation` validate numerical `background_data` columns up front and raise {exc}`~xai_auditor.NumericalIntegrityError` on `NaN`/`Inf`. `audit_fidelity` relies on the supplied model/inputs and raises {exc}`~xai_auditor.NumericalIntegrityError` when baseline evaluated attributions or model predictions are non-finite.
- **Categorical auto-detection**: When `categorical_features=None`, `stability` and `manipulation` classify non-numeric columns—or numeric columns with `1` to `4` finite integer-valued unique entries (and fewer unique values than rows for floats)—as categorical. Pass `categorical_features=[...]` explicitly whenever integer-coded ordinal variables have `<= 4` levels or true categorical codes have `>= 5` levels.
- **Model callable priority**: `fidelity` and `manipulation` check `callable(model)` **before** `.predict_proba` or `.predict`, and reject discrete integer or boolean classification outputs (probabilities are required). Ensure custom model wrappers return continuous float outputs for the intended `target_class`.

### Reproducibility & `random_state` Defaults
Stochastic behavior enters audits from two independent sources:

1. **Auditor sampling seeds**: `audit_fidelity` and `audit_manipulation` default to `random_state=42`, whereas **`audit_stability` defaults to `random_state=None`** (unseeded). Set `random_state` explicitly whenever deterministic regression checks or reproducible CI comparisons are needed.
2. **Explainer stochasticity**: Monte Carlo explainers (such as LIME or permutation/Kernel SHAP) carry their own internal RNG state. Even when the auditor seed is fixed, an unseeded stochastic explainer will vary across calls (`audit_stability` surfaces this directly via `sampling_variance_mean` when `n_runs >= 2`).

---

## Heuristic Thresholds vs. Universal Standards

Several findings include heuristic cutoffs or convenience constants that should **never** be treated as universal cross-domain pass/fail gates:

- **Fidelity soft monotonicity (`<= 0.15` -> `INFO`, `> 0.15` -> `MEDIUM`)**: Non-linear interactions, correlated inputs, and probability saturation near `0` or `1` can legitimately trigger directional changes during marginal deletion.
- **Stability local Lipschitz (`<= 1.0` -> `INFO`, `> 1.0` -> `MEDIUM`)**: Because numerator `d_a` is unnormalized L2 attribution shift while denominator `d_x` is standardized by background feature standard deviations, doubling a model's output scale (e.g., logits vs. probabilities) scales Lipschitz ratios regardless of intrinsic stability.
- **Stability determinism (`sampling_variance_mean < 1e-10`)**: Floating-point noise tolerance for classifying deterministic vs. stochastic explainers.
- **Manipulation invariance bands (`0.02` probability, `0.05 * std(y)` regression) and `[20, 100]` score**: Fixed exploratory thresholds and penalty weights (`50 * mean_ras + 40 * (1 - mean_rbo)`, capped at `80`). A `95/100` score does not preclude adversarial manipulation under optimization-based attacks.
- **Drift PSI (`Severity.INFO` only)**: `audit_drift` intentionally **omits** rule-of-thumb PSI cutoffs (`0.1` / `0.25`) because PSI depends heavily on sample count, quantile ties, effective bin count, and `eps` smoothing.

---

## Unassessed Results & Unavailable Metrics (`None` / `is_assessed=False`)

`xai-auditor` refuses to fabricate substitute values (`0.0` or arbitrary epsilons) when mathematical preconditions fail:

- `is_assessed=False` occurs cleanly (without raising an exception) when no assessable observations exist—such as all `evaluated_mask` entries `False` (`coverage`, `fidelity`), zero common evaluated features across batches (`consistency`), all features below `min_samples` (`drift`), `n_runs=1` combined with `0/0` zero-distance or disjoint-mask comparisons (`stability`), or zero accepted prediction-invariant candidates (`manipulation`).
- Individual metrics become `None` when undefined—such as `mean_spearman` with `< 2` common features or tied ranks, `kendalls_w` with `< 3` explainers, `mean_standardized_wasserstein` when zero-variance reference features shift, `multivariate_energy_distance` on sparse LIME batches lacking complete rows, or `mean_ras` / `manipulation_score` when baseline attribution norms are `<= zero_threshold`.
- Inside `Auditor.run()` and the CLI, `is_assessed=False` still marks the dimension **`completed`** (exit code `0` in CLI) alongside explicit unassessed disclosures; always check `report.is_assessed` and key metric availability rather than relying solely on `result.all_succeeded`.

---

## Diagnostic Findings vs. Causal or Explanatory Correctness

Low finding counts or favorable metrics establish only **necessary diagnostic checks**, never proof of correctness:

- An explainer can score `100%` coverage, `1.0` cross-explainer consistency, `0.0` sampling variance, and `0.0` drift while attributing importance to leaked identifiers or spurious proxies learned by the model.
- Marginal perturbation metrics (`fidelity`, `stability`, `manipulation`) audit *how the trained model responds to input perturbations*, not whether the real-world phenomenon is causal.

---

## Appropriate and Inappropriate Use Cases

| Appropriate Use Cases | Inappropriate Use Cases |
| --- | --- |
| Comparing alternative explainers or hyperparameters (SHAP vs. LIME) on the *same* model, background sample, and evaluation set. | Certifying regulatory compliance, EU AI Act / SR 11-7 approval, or "model explainability sign-off" from audit outputs alone. |
| Catching numerical regressions (`NaN`/`Inf`, all-zero vectors, mismatched sparse masks, missing target classes) in ML pipelines. | Summarizing explanation quality with a single global score across dimensions. |
| Monitoring longitudinal explanation distribution shifts and top-driver swaps (`drift`), plus stochastic variance (`stability`). | Claiming certified worst-case adversarial robustness from `audit_manipulation`'s random sampling score. |
| Inspecting step-wise perturbation curves and directional monotonicity (`fidelity`) alongside domain error analysis. | Treating marginal perturbation results on heavily correlated features as ground-truth causal feature effects. |
