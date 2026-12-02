# `xai-auditor` v1.0.0 Tutorials

Welcome to the official beginner tutorial collection for **`xai-auditor` v1.0.0** (*Quantitative Explainability Auditing and Model Risk Management for Machine Learning*, Apache-2.0).

Repository: <https://github.com/cleanpigg/xai-auditor> | PyPI: <https://pypi.org/project/xai-auditor/1.0.0/>

These four step-by-step Jupyter notebooks guide you from your very first explanation audit through multi-explainer ingestion, all six individual audit dimensions, and exporting shareable JSON and HTML reports.

> **Important note on scope:** `xai-auditor` provides quantitative diagnostic metrics and structured findings to help inspect post-hoc explanations. Running or passing audits does **not** certify a model or guarantee that its explanations are trustworthy.

---

## Prerequisites

- **Python 3.11** (tested and verified with Python 3.11; Google Colab is supported out of the box).
- Basic familiarity with Python and standard machine learning workflows (training a classifier and splitting train/test data).
- Internet access in your notebook environment to install packages from PyPI and download the public datasets used in Notebooks 1–3.

---

## Installation

You can install `xai-auditor` with SHAP support directly from official PyPI:

```bash
pip install "xai-auditor[shap]==1.0.0"
```

Each notebook also includes its own `%pip install` cell at the top so it runs cleanly without prior manual setup (for example, Notebooks 2 and 3 install `xai-auditor[all]==1.0.0` to include LIME support as well).

---

## Tutorial Guide (In Recommended Order)

1. **[Getting Started with `xai-auditor` v1.0.0](./01_getting_started.ipynb)** (`01_getting_started.ipynb`)  
   - **Description:** A four-step introduction using the public **Telco Customer Churn** dataset (`7,043` customers). You install `xai-auditor[shap]==1.0.0`, train a `RandomForestClassifier`, generate SHAP explanations for the churn class (`class 1`), ingest them with `from_shap()`, and run `audit_coverage()`.  
   - **What you will accomplish:** Run your first end-to-end explanation audit and learn how to read an `AuditReport` (`feature_coverage_ratio`, `nan_count`, `inf_count`, `gini_coefficient`, and why `score` is `None`).

2. **[Integrating SHAP and LIME with `xai-auditor` v1.0.0](./02_shap_lime_integration.ipynb)** (`02_shap_lime_integration.ipynb`)  
   - **Description:** Reuses the same **Telco Customer Churn** dataset, trained `RandomForestClassifier`, `10` held-out test customers, and `30`-feature ordering to generate both SHAP (`TreeExplainer`) and LIME (`LimeTabularExplainer` with `num_features=30` and `discretize_continuous=False`) explanations for `Churn = Yes`, normalize both with `from_shap()` and `from_lime()`, and run `audit_coverage()` on each `ExplanationBatch`.  
   - **What you will accomplish:** Bring both SHAP and LIME explanations into `xai-auditor` consistently aligned on the same target class and feature space, and compare their coverage reports side by side.

3. **[Individual Audit Dimensions in `xai-auditor` v1.0.0](./03_individual_audit_dimensions.ipynb)** (`03_individual_audit_dimensions.ipynb`)  
   - **Description:** Covers **all six individual audit dimensions inside this single notebook** on the **Pima Indians Diabetes** dataset (`768` records, `8` features, `Outcome` target): `audit_coverage`, `audit_consistency` (comparing SHAP and LIME), `audit_fidelity`, `audit_stability`, `audit_manipulation`, and `audit_drift` (comparing `Age < 30` vs. `Age >= 30` patient cohorts).  
   - **What you will accomplish:** Understand what each of the six `xai-auditor` dimensions checks, call every standalone `audit_*` function directly, and interpret their diagnostic metrics and findings.

4. **[Generating, Viewing, and Exporting Reports in `xai-auditor` v1.0.0](./04_reporting.ipynb)** (`04_reporting.ipynb`)  
   - **Description:** Uses scikit-learn's **Breast Cancer Wisconsin** dataset (`569` samples, `30` features), trains a `RandomForestClassifier`, generates class-1 SHAP explanations, runs `Auditor().run(audits=["coverage", "fidelity", "stability"], ...)`, and exports the results using `to_json()`, `to_html()`, and `to_file()` (`audit_report.json`, `audit_report.html`, and `coverage_report.json`).  
   - **What you will accomplish:** Generate structured JSON and standalone HTML audit reports from both `AuditRunResult` and individual `AuditReport` objects, save them to disk, and inspect or download the generated files.

---

## Running in Google Colab

You can run any of these notebooks directly in your browser without local setup:

1. Open [Google Colab](https://colab.research.google.com/).
2. In the menu, select **File -> Open notebook** and switch to the **GitHub** tab.
3. Enter `cleanpigg/xai-auditor` (or the repository URL) and select one of the four notebooks under `examples/tutorials/`.
4. Execute the cells **in order from top to bottom** (for example via **Runtime -> Run all**). Running cells sequentially ensures the `%pip install` cell installs `xai-auditor==1.0.0` before imports and data loading run.

---

## Execution Note

All four notebooks call the real `xai-auditor==1.0.0` package, real machine learning models, and real explainers (`shap` and `lime`) rather than mocked outputs. Minor numerical differences can occur between runs across different environments, dependency versions, or stochastic sampling steps.
