import { 
  GovernanceReport, 
  RiskSummary, 
  ExplanationRecord,
  DimensionBreakdownItem,
  EvidenceLog
} from '../../src/types';
import { getDatasetById } from '../data/datasets';
import { SUPPORTED_MODELS } from '../models/modelEngine';
import { runStabilityAuditEngine } from '../auditors/stabilityAuditor';
import { runFidelityAuditEngine } from '../auditors/fidelityAuditor';
import { runConsistencyAuditEngine } from '../auditors/consistencyAuditor';
import { runManipulationAuditEngine } from '../auditors/manipulationAuditor';
import { runDriftAuditEngine } from '../auditors/driftAuditor';
import { runCoverageAuditEngine } from '../auditors/coverageAuditor';
import { generateExplanation } from '../xai/xaiEngine';

const auditHistory: GovernanceReport[] = [];
const explanationRepo: ExplanationRecord[] = [];

// Seed repository with initial explanation records
function seedExplanationRepo() {
  if (explanationRepo.length > 0) return;

  const datasetId = 'credit_risk_v32';
  const dataset = getDatasetById(datasetId);
  if (!dataset) return;

  for (let i = 0; i < 15; i++) {
    const inst = dataset.X[i];
    const expShap = generateExplanation(datasetId, 'xgboost', inst, 'SHAP');
    const expLime = generateExplanation(datasetId, 'xgboost', inst, 'LIME');

    const inputFeats: Record<string, number> = {};
    dataset.feature_names.forEach((f, j) => {
      inputFeats[f] = Number(inst[j].toFixed(2));
    });

    const now = Date.now() - (15 - i) * 60000;
    explanationRepo.push({
      prediction_id: `PRED-CR-${1000 + i}-S`,
      instance_id: `CR-${1000 + i}`,
      dataset_id: datasetId,
      dataset_version: '3.2-prod',
      model_type: 'xgboost',
      model_version: '1.4.2',
      timestamp: new Date(now).toISOString(),
      epoch_time: Math.floor(now / 1000),
      explainer_type: 'SHAP',
      explainer_config: { background_samples: 30, n_permutations: 25 },
      input_features: inputFeats,
      prediction: expShap.prediction,
      prediction_label: expShap.prediction_label,
      confidence: expShap.confidence,
      probabilities: expShap.probabilities,
      feature_attributions: expShap.shap_attributions || expShap.feature_attributions,
      base_value: expShap.base_value,
      latency_ms: expShap.latency_ms,
      audit_tag: 'PRODUCTION_MONITOR'
    });

    explanationRepo.push({
      prediction_id: `PRED-CR-${1000 + i}-L`,
      instance_id: `CR-${1000 + i}`,
      dataset_id: datasetId,
      dataset_version: '3.2-prod',
      model_type: 'xgboost',
      model_version: '1.4.2',
      timestamp: new Date(now + 1000).toISOString(),
      epoch_time: Math.floor((now + 1000) / 1000),
      explainer_type: 'LIME',
      explainer_config: { kernel_width: 0.75, num_samples: 50 },
      input_features: inputFeats,
      prediction: expLime.prediction,
      prediction_label: expLime.prediction_label,
      confidence: expLime.confidence,
      probabilities: expLime.probabilities,
      feature_attributions: expLime.lime_attributions || expLime.feature_attributions,
      base_value: expLime.base_value,
      latency_ms: expLime.latency_ms,
      audit_tag: 'SURROGATE_VALIDATION'
    });
  }
}

seedExplanationRepo();

export function executeFullAudit(params: {
  dataset_id: string;
  model_type: string;
  lead_auditor?: string;
}): {
  report: GovernanceReport;
  dimension_results: any;
  risk_summary: RiskSummary;
} {
  const dataset = getDatasetById(params.dataset_id);
  if (!dataset) throw new Error(`Dataset '${params.dataset_id}' not found.`);

  const modelMeta = SUPPORTED_MODELS.find(m => m.id === params.model_type) || {
    name: params.model_type.toUpperCase()
  };

  // Run all 6 auditors in parallel/sequence
  const stability = runStabilityAuditEngine(params.dataset_id, params.model_type, 0.02, 15);
  const fidelity = runFidelityAuditEngine(params.dataset_id, params.model_type, 15);
  const consistency = runConsistencyAuditEngine(params.dataset_id, params.model_type, 3, 15);
  const manipulation = runManipulationAuditEngine(params.dataset_id, params.model_type, 8);
  const drift = runDriftAuditEngine(params.dataset_id, params.model_type, 'temporal_drift', 20);
  const coverage = runCoverageAuditEngine(params.dataset_id, params.model_type, 20);

  const dimensionWeights: Record<string, number> = {
    Stability: 0.20,
    Fidelity: 0.25,
    Consistency: 0.15,
    'Manipulation Resistance': 0.15,
    Drift: 0.15,
    Coverage: 0.10
  };

  const dimension_breakdown: DimensionBreakdownItem[] = [
    { dimension: 'Stability', score: stability.score, weight_pct: 20, weighted_val: Number((stability.score * 0.20).toFixed(1)) },
    { dimension: 'Fidelity', score: fidelity.score, weight_pct: 25, weighted_val: Number((fidelity.score * 0.25).toFixed(1)) },
    { dimension: 'Consistency', score: consistency.score, weight_pct: 15, weighted_val: Number((consistency.score * 0.15).toFixed(1)) },
    { dimension: 'Manipulation Resistance', score: manipulation.score, weight_pct: 15, weighted_val: Number((manipulation.score * 0.15).toFixed(1)) },
    { dimension: 'Drift', score: drift.score, weight_pct: 15, weighted_val: Number((drift.score * 0.15).toFixed(1)) },
    { dimension: 'Coverage', score: coverage.score, weight_pct: 10, weighted_val: Number((coverage.score * 0.10).toFixed(1)) }
  ];

  const overallScore = Math.round(
    dimension_breakdown.reduce((acc, item) => acc + item.weighted_val, 0)
  );

  let risk_level: RiskSummary['risk_level'] = 'Low Risk';
  let risk_color = '#10b981';
  let badge_class = 'bg-emerald-100 text-emerald-800 border-emerald-300';
  let approval_status = 'Approved for Unconditional Production Deployment';
  let recommendation = 'Model explainability pipeline adheres to SR 11-7 and EU AI Act Art. 13 standards.';

  if (overallScore < 60) {
    risk_level = 'Critical Risk';
    risk_color = '#ef4444';
    badge_class = 'bg-rose-100 text-rose-800 border-rose-300';
    approval_status = 'Deployment Rejected / Hard Re-Audit Mandated';
    recommendation = 'Critical failure in explainability fidelity and stability. Model explanations must be recalibrated before deployment.';
  } else if (overallScore < 75) {
    risk_level = 'High Risk';
    risk_color = '#f59e0b';
    badge_class = 'bg-amber-100 text-amber-800 border-amber-300';
    approval_status = 'Conditional Approval with Mandatory Secondary Review';
    recommendation = 'Monitor drift and local stability closely under daily telemetry feeds.';
  } else if (overallScore < 85) {
    risk_level = 'Medium Risk';
    risk_color = '#3b82f6';
    badge_class = 'bg-blue-100 text-blue-800 border-blue-300';
    approval_status = 'Approved with Standard Governance Telemetry';
    recommendation = 'Model passes all baseline assurance requirements with minor cross-method variance.';
  }

  const keyFindings: string[] = [
    stability.finding,
    fidelity.finding,
    consistency.finding,
    manipulation.finding,
    drift.finding,
    coverage.finding
  ];

  const evidence_logs: EvidenceLog[] = [
    { step: 'Local Lipschitz Stability Verification', status: stability.score >= 75 ? 'PASS' : 'WARN', details: `Score: ${stability.score}/100. ${stability.finding}` },
    { step: 'ROAR / KAR Faithfulness Curve Audit', status: fidelity.score >= 70 ? 'PASS' : 'WARN', details: `Score: ${fidelity.score}/100. ${fidelity.finding}` },
    { step: 'Cross-Method Consensus (SHAP vs LIME)', status: consistency.score >= 70 ? 'PASS' : 'WARN', details: `Score: ${consistency.score}/100. ${consistency.finding}` },
    { step: 'Adversarial Manipulation Index', status: manipulation.score >= 70 ? 'PASS' : 'WARN', details: `Score: ${manipulation.score}/100. ${manipulation.finding}` },
    { step: 'Population Stability Index (PSI) Drift', status: drift.score >= 70 ? 'PASS' : 'WARN', details: `Score: ${drift.score}/100. ${drift.finding}` },
    { step: 'Operational Coverage & SLA Latency', status: coverage.score >= 80 ? 'PASS' : 'WARN', details: `Score: ${coverage.score}/100. ${coverage.finding}` }
  ];

  const now = new Date();
  const auditId = `AUD-${now.getFullYear()}-${Math.floor(1000 + Math.random() * 9000)}`;

  const report: GovernanceReport = {
    audit_id: auditId,
    title: `Explainability Assurance Audit: ${modelMeta.name} on ${dataset.name}`,
    audit_date: now.toLocaleDateString('en-US', { year: 'numeric', month: 'short', day: 'numeric' }),
    timestamp: now.toISOString(),
    model_name: modelMeta.name,
    model_type: params.model_type,
    model_metadata: {
      model_name: modelMeta.name,
      algorithm: modelMeta.name,
      model_version: '1.4.2-prod',
      domain: dataset.domain
    },
    dataset_id: params.dataset_id,
    dataset_name: dataset.name,
    dataset_domain: dataset.domain,
    lead_auditor: params.lead_auditor || 'Lead AI Risk Officer',
    framework_version: 'SR 11-7 / EU AI Act NIST-AIR-v2.4',
    overall_score: overallScore,
    risk_level,
    risk_color,
    approval_status,
    recommendation,
    key_findings: keyFindings,
    dimension_scores: {
      stability: stability.score,
      fidelity: fidelity.score,
      consistency: consistency.score,
      manipulation: manipulation.score,
      drift: drift.score,
      coverage: coverage.score
    },
    dimension_breakdown,
    executive_summary: `Independent algorithmic assurance verification of ${modelMeta.name} trained on ${dataset.name} yielded an overall composite Explainability Trust Score of ${overallScore}/100, placing the system in the ${risk_level} tier (${approval_status}).`,
    dimension_results: {
      stability,
      fidelity,
      consistency,
      drift,
      manipulation,
      coverage
    },
    evidence_logs
  };

  auditHistory.unshift(report);

  // Also log newly computed explanations to repository
  const sample = dataset.X[0];
  const newExp = generateExplanation(params.dataset_id, params.model_type, sample, 'both');
  const inputFeats: Record<string, number> = {};
  dataset.feature_names.forEach((f, j) => {
    inputFeats[f] = Number(sample[j].toFixed(2));
  });

  explanationRepo.unshift({
    prediction_id: `AUD-PRED-${Date.now()}`,
    instance_id: `SAMPLE-${Math.floor(Math.random() * 1000)}`,
    dataset_id: params.dataset_id,
    dataset_version: '1.0-audit',
    model_type: params.model_type,
    model_version: '1.4.2',
    timestamp: now.toISOString(),
    epoch_time: Math.floor(Date.now() / 1000),
    explainer_type: 'SHAP',
    explainer_config: { background_samples: 30 },
    input_features: inputFeats,
    prediction: newExp.prediction,
    prediction_label: newExp.prediction_label,
    confidence: newExp.confidence,
    probabilities: newExp.probabilities,
    feature_attributions: newExp.shap_attributions || newExp.feature_attributions,
    base_value: newExp.base_value,
    latency_ms: newExp.latency_ms,
    audit_tag: `AUDIT_${auditId}`
  });

  const risk_summary: RiskSummary = {
    overall_score: overallScore,
    risk_level,
    risk_color,
    badge_class,
    approval_status,
    recommendation,
    key_findings: keyFindings,
    dimension_breakdown
  };

  return {
    report,
    dimension_results: {
      stability,
      fidelity,
      consistency,
      manipulation,
      drift,
      coverage
    },
    risk_summary
  };
}

export function getAuditReportsHistory(): GovernanceReport[] {
  if (auditHistory.length === 0) {
    // Generate initial report
    executeFullAudit({ dataset_id: 'credit_risk_v32', model_type: 'xgboost' });
  }
  return auditHistory;
}

export function getAuditReportDetail(auditId: string): GovernanceReport | undefined {
  if (auditHistory.length === 0) {
    getAuditReportsHistory();
  }
  return auditHistory.find(r => r.audit_id === auditId);
}

export function queryExplanationRepository(params?: {
  dataset_id?: string;
  model_type?: string;
  explainer_type?: string;
  limit?: number;
}): { records: ExplanationRecord[]; stats: any } {
  seedExplanationRepo();
  let results = [...explanationRepo];

  if (params?.dataset_id) {
    results = results.filter(r => r.dataset_id === params.dataset_id);
  }
  if (params?.model_type) {
    results = results.filter(r => r.model_type === params.model_type);
  }
  if (params?.explainer_type) {
    results = results.filter(r => r.explainer_type.toLowerCase() === params.explainer_type?.toLowerCase());
  }

  const limit = params?.limit || 50;
  const sliced = results.slice(0, limit);

  return {
    records: sliced,
    stats: {
      total_records: results.length,
      shap_count: results.filter(r => r.explainer_type === 'SHAP').length,
      lime_count: results.filter(r => r.explainer_type === 'LIME').length,
      avg_latency_ms: Math.round(results.reduce((a, b) => a + b.latency_ms, 0) / Math.max(1, results.length))
    }
  };
}
