export interface DatasetMeta {
  id: string;
  name: string;
  domain: string;
  description: string;
  target_col: string;
  target_labels: string[];
  feature_names: string[];
  feature_display_names: Record<string, string>;
  total_records: number;
  positive_class_ratio: number;
}

export interface ColumnPreviewMeta {
  name: string;
  type: 'numeric' | 'categorical';
  unique_count: number;
  null_count: number;
  sample_values: string[];
  is_likely_target: boolean;
}

export interface DatasetPreviewResult {
  total_rows: number;
  total_columns: number;
  columns: ColumnPreviewMeta[];
  preview_rows: Record<string, any>[];
  suggested_target: string;
}

export interface ModelMeta {
  id: string;
  name: string;
  category: string;
  description: string;
}

export interface ModelInfo {
  dataset_id: string;
  model_type: string;
  model_version: string;
  metrics: {
    accuracy: number;
    precision: number;
    recall: number;
    f1_score: number;
    roc_auc: number;
    train_samples: number;
    test_samples: number;
  };
  feature_names: string[];
}

export interface ExplanationRecord {
  prediction_id: string;
  instance_id: string;
  dataset_id: string;
  dataset_version: string;
  model_type: string;
  model_version: string;
  timestamp: string;
  epoch_time: number;
  explainer_type: 'SHAP' | 'LIME';
  explainer_config: Record<string, any>;
  input_features: Record<string, number>;
  prediction: number;
  prediction_label: string;
  confidence: number;
  probabilities: number[];
  feature_attributions: Record<string, number>;
  base_value: number;
  latency_ms: number;
  audit_tag: string;
}

export interface StabilityResult {
  dimension: 'Stability';
  score: number;
  metrics: {
    attribution_variance: number;
    feature_rank_correlation: number;
    local_consistency_score: number;
    stability_index: number;
  };
  parameters: {
    explainer_type: string;
    tested_instances: number;
    perturbation_epsilon: number;
    perturbations_per_instance: number;
  };
  feature_level_stability: Record<string, {
    variance: number;
    stability_pct: number;
    status: 'Stable' | 'Moderate' | 'Unstable';
  }>;
  example_evaluations: Array<{
    instance_id: number;
    original_values: Record<string, number>;
    perturbed_values: Record<string, number>;
    original_attributions: Record<string, number>;
    perturbed_attributions: Record<string, number>;
    rank_correlation: number;
    local_consistency: number;
  }>;
  finding: string;
}

export interface FidelityResult {
  dimension: 'Fidelity';
  score: number;
  metrics: {
    fidelity_score: number;
    attribution_effectiveness: number;
    explanation_faithfulness_score: number;
    insertion_recovery_rate: number;
  };
  parameters: {
    explainer_type: string;
    tested_instances: number;
    removal_baseline: string;
    insertion_strategy: string;
  };
  step_curves: Array<{
    feature_step: number;
    removal_impact: number;
    insertion_recovery_pct: number;
  }>;
  finding: string;
}

export interface ConsistencyResult {
  dimension: 'Consistency';
  score: number;
  comparison: string;
  metrics: {
    top_k_feature_overlap: number;
    rank_correlation: number;
    sign_agreement: number;
    attribution_similarity: number;
    consistency_score: number;
  };
  parameters: {
    top_k: number;
    tested_instances: number;
    methods: string[];
  };
  feature_agreement_analysis: Array<{
    feature: string;
    agreement_rate: number;
    status: 'Consensus' | 'Moderate Divergence' | 'High Conflict';
  }>;
  instance_comparisons: Array<{
    instance_id: number;
    top_k_shap: string[];
    top_k_lime: string[];
    top_k_jaccard: number;
    rank_correlation: number;
    sign_agreement: number;
    cosine_similarity: number;
    shap_attributions: Record<string, number>;
    lime_attributions: Record<string, number>;
  }>;
  finding: string;
}

export interface DriftResult {
  dimension: 'Drift';
  score: number;
  metrics: {
    population_stability_index: number;
    attribution_drift_metric: number;
    max_feature_psi: number;
    drift_risk_score: number;
  };
  parameters: {
    scenario: string;
    baseline_window_samples: number;
    monitoring_window_samples: number;
    explainer_type: string;
  };
  feature_drift_breakdown: Array<{
    feature: string;
    psi: number;
    wasserstein_distance: number;
    baseline_importance: number;
    target_importance: number;
    relative_shift_pct: number;
    status: 'Stable' | 'Moderate Drift' | 'Severe Drift';
  }>;
  finding: string;
}

export interface ManipulationResult {
  dimension: 'Manipulation Resistance';
  score: number;
  metrics: {
    explanation_manipulation_index: number;
    attribution_variability: number;
    ranking_instability_score: number;
    lime_emi: number;
    shap_emi: number;
    manipulation_risk_score: number;
  };
  parameters: {
    tested_instances: number;
    lime_configs_tested: number;
    shap_configs_tested: number;
  };
  lime_config_comparison: Array<{
    config_name: string;
    top_feature: string;
    attributions: Record<string, number>;
  }>;
  shap_config_comparison: Array<{
    config_name: string;
    top_feature: string;
    attributions: Record<string, number>;
  }>;
  finding: string;
}

export interface CoverageResult {
  dimension: 'Coverage';
  score: number;
  metrics: {
    explanation_generation_success_rate: number;
    missing_explanation_rate: number;
    explanation_latency_avg_ms: number;
    explanation_latency_p50_ms: number;
    explanation_latency_p95_ms: number;
    explanation_latency_p99_ms: number;
    coverage_score: number;
  };
  parameters: {
    explainer_type: string;
    tested_requests: number;
  };
  latency_distribution: Array<{
    metric: string;
    ms: number;
  }>;
  finding: string;
}

export interface DimensionBreakdownItem {
  dimension: string;
  score: number;
  weight_pct: number;
  weighted_val: number;
}

export interface RiskSummary {
  overall_score: number;
  risk_level: 'Low Risk' | 'Medium Risk' | 'High Risk' | 'Critical Risk';
  risk_color: string;
  badge_class: string;
  approval_status: string;
  recommendation: string;
  key_findings: string[];
  dimension_breakdown: DimensionBreakdownItem[];
}

export interface EvidenceLog {
  step: string;
  status: 'PASS' | 'WARN' | 'FAIL';
  details: string;
}

export interface GovernanceReport {
  audit_id: string;
  title: string;
  audit_date: string;
  timestamp: string;
  model_name: string;
  model_type: string;
  model_metadata?: {
    model_name: string;
    algorithm: string;
    model_version: string;
    domain: string;
  };
  dataset_id: string;
  dataset_name: string;
  dataset_domain: string;
  lead_auditor: string;
  framework_version: string;
  overall_score: number;
  risk_level: string;
  risk_color: string;
  approval_status: string;
  recommendation: string;
  key_findings: string[];
  dimension_scores: {
    stability: number;
    fidelity: number;
    consistency: number;
    manipulation: number;
    drift: number;
    coverage: number;
  };
  dimension_breakdown?: DimensionBreakdownItem[];
  executive_summary: string;
  dimension_results?: {
    stability?: StabilityResult;
    fidelity?: FidelityResult;
    consistency?: ConsistencyResult;
    drift?: DriftResult;
    manipulation?: ManipulationResult;
    coverage?: CoverageResult;
  };
  evidence_logs: EvidenceLog[];
}
