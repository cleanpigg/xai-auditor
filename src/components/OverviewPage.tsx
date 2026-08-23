import React from 'react';
import { 
  ShieldCheck, 
  AlertTriangle, 
  CheckCircle2, 
  ArrowRight, 
  Play, 
  Database, 
  Cpu, 
  FileText, 
  Microscope,
  Zap,
  BarChart3,
  GitCompare,
  Sliders,
  Activity,
  Clock,
  Sparkles
} from 'lucide-react';
import { GovernanceReport, RiskSummary, DatasetMeta, ModelInfo } from '../types';
import { NavSection } from './Sidebar';

interface OverviewPageProps {
  report: GovernanceReport | null;
  riskSummary: RiskSummary | null;
  dataset: DatasetMeta | undefined;
  modelType: string;
  modelInfo: ModelInfo | null;
  onNavigateSection: (section: NavSection) => void;
  onRunAudit: () => void;
  isRunningAudit: boolean;
  onInspectDimension?: (dimId: string) => void;
}

export const OverviewPage: React.FC<OverviewPageProps> = ({
  report,
  riskSummary,
  dataset,
  modelType,
  modelInfo,
  onNavigateSection,
  onRunAudit,
  isRunningAudit,
  onInspectDimension
}) => {
  const score = report?.overall_score ?? riskSummary?.overall_score;
  const riskLevel = report?.risk_level ?? riskSummary?.risk_level ?? 'Unassessed';
  const approvalStatus = report?.approval_status ?? riskSummary?.approval_status ?? 'Pending Evaluation';
  const recommendation = report?.recommendation ?? riskSummary?.recommendation ?? 'Run full audit to generate quantitative assurance conclusions.';
  const keyFindings = report?.key_findings ?? riskSummary?.key_findings ?? [];
  const hasAudit = Boolean(report || riskSummary);

  const dimScores = report?.dimension_scores ?? {
    stability: 82,
    fidelity: 77,
    consistency: 65,
    manipulation: 58,
    drift: 91,
    coverage: 99
  };

  const getRiskBadge = (level: string) => {
    switch (level) {
      case 'Low Risk':
        return { bg: 'bg-emerald-50 text-emerald-800 border-emerald-300', dot: 'bg-emerald-500' };
      case 'Medium Risk':
        return { bg: 'bg-amber-50 text-amber-800 border-amber-300', dot: 'bg-amber-500' };
      case 'High Risk':
        return { bg: 'bg-orange-50 text-orange-800 border-orange-300', dot: 'bg-orange-500' };
      case 'Critical Risk':
        return { bg: 'bg-rose-50 text-rose-800 border-rose-300', dot: 'bg-rose-500' };
      default:
        return { bg: 'bg-slate-100 text-slate-700 border-slate-300', dot: 'bg-slate-400' };
    }
  };

  const badge = getRiskBadge(riskLevel);

  const dimensionCards = [
    {
      id: 'stability',
      name: '1. Stability',
      weight: '25%',
      score: dimScores.stability,
      icon: Zap,
      status: dimScores.stability >= 80 ? 'Pass' : dimScores.stability >= 60 ? 'Warning' : 'Fail',
      summary: 'Attribution variance under noise perturbations'
    },
    {
      id: 'fidelity',
      name: '2. Fidelity',
      weight: '25%',
      score: dimScores.fidelity,
      icon: BarChart3,
      status: dimScores.fidelity >= 80 ? 'Pass' : dimScores.fidelity >= 60 ? 'Warning' : 'Fail',
      summary: 'ROAR & KAR feature ablation alignment'
    },
    {
      id: 'consistency',
      name: '3. Consistency',
      weight: '15%',
      score: dimScores.consistency,
      icon: GitCompare,
      status: dimScores.consistency >= 80 ? 'Pass' : dimScores.consistency >= 60 ? 'Warning' : 'Fail',
      summary: 'Top-k driver concordance (SHAP vs LIME)'
    },
    {
      id: 'manipulation',
      name: '4. Manipulation',
      weight: '20%',
      score: dimScores.manipulation,
      icon: Sliders,
      status: dimScores.manipulation >= 80 ? 'Pass' : dimScores.manipulation >= 60 ? 'Warning' : 'Fail',
      summary: 'Robustness to explainer parameter tuning'
    },
    {
      id: 'drift',
      name: '5. Drift',
      weight: '10%',
      score: dimScores.drift,
      icon: Activity,
      status: dimScores.drift >= 80 ? 'Pass' : dimScores.drift >= 60 ? 'Warning' : 'Fail',
      summary: 'Population Stability Index (PSI) tracking'
    },
    {
      id: 'coverage',
      name: '6. Coverage',
      weight: '5%',
      score: dimScores.coverage,
      icon: Clock,
      status: dimScores.coverage >= 80 ? 'Pass' : dimScores.coverage >= 60 ? 'Warning' : 'Fail',
      summary: 'Inference SLA & latency percentiles'
    }
  ];

  return (
    <div className="space-y-6 max-w-6xl mx-auto">
      
      {/* Workflow Progress Banner */}
      <div className="bg-white border border-slate-200 rounded-xl p-4 shadow-xs">
        <div className="flex items-center justify-between mb-3">
          <span className="text-xs font-bold font-mono uppercase tracking-wider text-slate-500">
            Assurance Workflow Progression
          </span>
          <span className="text-xs font-medium text-slate-500">
            {hasAudit ? 'Audit Complete • Ready for Review' : 'Setup In Progress'}
          </span>
        </div>

        <div className="grid grid-cols-2 md:grid-cols-4 gap-2 text-xs">
          
          {/* Step 1 */}
          <button
            onClick={() => onNavigateSection('dataset')}
            className="flex items-center space-x-2.5 p-2.5 rounded-lg bg-slate-50 hover:bg-slate-100/80 border border-slate-200 text-left transition cursor-pointer"
          >
            <div className="w-6 h-6 rounded-full bg-emerald-100 text-emerald-800 font-bold flex items-center justify-center shrink-0 text-[11px]">
              ✓
            </div>
            <div className="min-w-0">
              <div className="font-semibold text-slate-800 truncate">1. Dataset</div>
              <div className="text-[11px] text-slate-500 truncate">{dataset?.name || 'Ingested'}</div>
            </div>
          </button>

          {/* Step 2 */}
          <button
            onClick={() => onNavigateSection('analysis')}
            className="flex items-center space-x-2.5 p-2.5 rounded-lg bg-slate-50 hover:bg-slate-100/80 border border-slate-200 text-left transition cursor-pointer"
          >
            <div className="w-6 h-6 rounded-full bg-emerald-100 text-emerald-800 font-bold flex items-center justify-center shrink-0 text-[11px]">
              ✓
            </div>
            <div className="min-w-0">
              <div className="font-semibold text-slate-800 truncate">2. Model Calibrated</div>
              <div className="text-[11px] text-slate-500 truncate">{modelType.toUpperCase()} ({modelInfo ? `${(modelInfo.metrics.roc_auc * 100).toFixed(0)}% AUC` : 'Ready'})</div>
            </div>
          </button>

          {/* Step 3 */}
          <button
            onClick={() => onNavigateSection('results')}
            className={`flex items-center space-x-2.5 p-2.5 rounded-lg border text-left transition cursor-pointer ${
              hasAudit ? 'bg-slate-50 hover:bg-slate-100/80 border-slate-200' : 'bg-slate-50/50 border-dashed border-slate-300'
            }`}
          >
            <div className={`w-6 h-6 rounded-full font-bold flex items-center justify-center shrink-0 text-[11px] ${
              hasAudit ? 'bg-emerald-100 text-emerald-800' : 'bg-slate-200 text-slate-600'
            }`}>
              {hasAudit ? '✓' : '3'}
            </div>
            <div className="min-w-0">
              <div className="font-semibold text-slate-800 truncate">3. Audit Scored</div>
              <div className="text-[11px] text-slate-500 truncate">{hasAudit ? `Score ${score}/100` : 'Pending'}</div>
            </div>
          </button>

          {/* Step 4 */}
          <button
            onClick={() => onNavigateSection('reports')}
            className={`flex items-center space-x-2.5 p-2.5 rounded-lg border text-left transition cursor-pointer ${
              hasAudit ? 'bg-slate-50 hover:bg-slate-100/80 border-slate-200' : 'bg-slate-50/50 border-dashed border-slate-300'
            }`}
          >
            <div className={`w-6 h-6 rounded-full font-bold flex items-center justify-center shrink-0 text-[11px] ${
              hasAudit ? 'bg-emerald-100 text-emerald-800' : 'bg-slate-200 text-slate-600'
            }`}>
              {hasAudit ? '✓' : '4'}
            </div>
            <div className="min-w-0">
              <div className="font-semibold text-slate-800 truncate">4. Dossier Ready</div>
              <div className="text-[11px] text-slate-500 truncate">{hasAudit ? 'SR 11-7 Report' : 'Pending'}</div>
            </div>
          </button>

        </div>
      </div>

      {/* Primary State Card: Executive Summary & What is Current State */}
      <div className="bg-white border border-slate-200 rounded-xl p-6 shadow-xs">
        <div className="flex flex-col lg:flex-row lg:items-center justify-between gap-6 pb-6 border-b border-slate-100">
          
          <div className="space-y-1.5 max-w-2xl">
            <div className="flex items-center space-x-2 text-xs text-slate-500 font-medium">
              <span>Model Risk Management</span>
              <span>•</span>
              <span className="font-semibold text-slate-700">{dataset?.name}</span>
              <span>•</span>
              <span className="font-mono text-slate-600">{modelType.toUpperCase()}</span>
            </div>

            <h1 className="text-xl sm:text-2xl font-bold text-slate-900 tracking-tight">
              {hasAudit ? 'Explanation Trustworthiness Assessment' : 'Ready to Execute Assurance Audit'}
            </h1>

            <p className="text-xs sm:text-sm text-slate-600 leading-relaxed">
              {hasAudit 
                ? `Systematic quantitative evaluation of SHAP and LIME explanatory faithfulness, sensitivity to perturbations, cross-method consensus, and drift resilience.`
                : `Upload or select your dataset and start the evaluation to audit explanation stability, fidelity, consistency, manipulation risk, drift, and generation coverage.`
              }
            </p>
          </div>

          {/* Hero Composite Score Tile */}
          {hasAudit ? (
            <div className="flex items-center gap-4 bg-slate-50 border border-slate-200 rounded-xl p-4 sm:px-5 shrink-0">
              <div className="text-right">
                <div className="text-[11px] uppercase tracking-wider text-slate-500 font-semibold font-mono">
                  Composite Index
                </div>
                <div className="text-3xl sm:text-4xl font-extrabold font-mono text-slate-900 tracking-tight">
                  {score}
                  <span className="text-sm font-normal text-slate-400">/100</span>
                </div>
              </div>
              <div className="h-10 w-px bg-slate-200" />
              <div className="space-y-1">
                <div className={`inline-flex items-center px-2.5 py-0.5 rounded-full text-xs font-bold border ${badge.bg}`}>
                  <span className={`w-1.5 h-1.5 rounded-full mr-1.5 ${badge.dot}`} />
                  {riskLevel}
                </div>
                <div className="text-[11px] text-slate-500 font-medium truncate">
                  {approvalStatus}
                </div>
              </div>
            </div>
          ) : (
            <button
              onClick={onRunAudit}
              disabled={isRunningAudit}
              className="flex items-center space-x-2 px-5 py-3 rounded-xl bg-slate-900 hover:bg-slate-800 text-white text-xs font-bold shadow-sm transition cursor-pointer"
            >
              <Play className="w-4 h-4 fill-current text-emerald-400" />
              <span>Run Full Explanation Audit</span>
            </button>
          )}

        </div>

        {/* Actionable Next Steps ("What Action Should You Take Next?") */}
        <div className="mt-6 p-4 rounded-xl bg-slate-50/80 border border-slate-200 flex flex-col sm:flex-row sm:items-center justify-between gap-4">
          <div>
            <div className="text-xs font-bold text-slate-800 flex items-center space-x-1.5">
              <AlertTriangle className="w-4 h-4 text-amber-600" />
              <span>Recommended Next Actions for Auditor</span>
            </div>
            <p className="text-xs text-slate-600 mt-1 max-w-2xl leading-relaxed">
              {dimScores.manipulation < 70 
                ? 'Dimension 4 (Manipulation Resistance) indicates sensitivity to explainer hyperparameter tuning. Inspect empirical evidence or adjust background sample parameters before sign-off.'
                : 'All dimensions exceed baseline assurance thresholds. Review the formal governance dossier and sign off for production deployment.'
              }
            </p>
          </div>

          <div className="flex items-center space-x-2 shrink-0">
            <button
              onClick={() => onNavigateSection('evidence')}
              className="px-3 py-1.5 rounded-lg bg-white border border-slate-200 hover:bg-slate-100 text-slate-700 text-xs font-semibold shadow-2xs transition cursor-pointer flex items-center space-x-1"
            >
              <Microscope className="w-3.5 h-3.5 text-slate-500" />
              <span>Inspect Evidence</span>
            </button>

            <button
              onClick={() => onNavigateSection('reports')}
              className="px-3 py-1.5 rounded-lg bg-slate-900 hover:bg-slate-800 text-white text-xs font-semibold shadow-2xs transition cursor-pointer flex items-center space-x-1"
            >
              <FileText className="w-3.5 h-3.5 text-emerald-400" />
              <span>Open Dossier</span>
            </button>
          </div>
        </div>

        {/* 6 Dimension Trust Summary Grid */}
        <div className="mt-6">
          <div className="flex items-center justify-between mb-3">
            <span className="text-xs font-bold font-mono uppercase tracking-wider text-slate-500">
              6-Dimension Assurance Ratings
            </span>
            <button
              onClick={() => onNavigateSection('results')}
              className="text-xs font-semibold text-slate-700 hover:text-slate-900 flex items-center space-x-1"
            >
              <span>View Full Scorecard</span>
              <ArrowRight className="w-3 h-3" />
            </button>
          </div>

          <div className="grid grid-cols-2 md:grid-cols-3 lg:grid-cols-6 gap-3">
            {dimensionCards.map((dim) => {
              const isPass = dim.score >= 80;
              const isWarn = dim.score >= 60 && dim.score < 80;
              return (
                <button
                  key={dim.id}
                  onClick={() => {
                    if (onInspectDimension) {
                      onInspectDimension(dim.id);
                    } else {
                      onNavigateSection('evidence');
                    }
                  }}
                  className="bg-slate-50 hover:bg-slate-100/80 border border-slate-200 rounded-lg p-3 text-left transition group cursor-pointer flex flex-col justify-between"
                >
                  <div>
                    <div className="flex items-center justify-between text-[11px] text-slate-500 mb-1.5">
                      <span className="font-semibold text-slate-700 truncate">{dim.name}</span>
                      <span className="font-mono text-[10px]">{dim.weight}</span>
                    </div>

                    <div className="flex items-baseline space-x-1">
                      <span className="text-xl font-bold font-mono text-slate-900">{dim.score}</span>
                      <span className="text-[10px] text-slate-400">/100</span>
                    </div>

                    <div className="w-full bg-slate-200 h-1 rounded-full mt-1.5 overflow-hidden">
                      <div
                        className={`h-full rounded-full ${
                          isPass ? 'bg-emerald-500' : isWarn ? 'bg-amber-500' : 'bg-rose-500'
                        }`}
                        style={{ width: `${dim.score}%` }}
                      />
                    </div>
                  </div>

                  <div className="mt-2.5 pt-1.5 border-t border-slate-200/60 text-[10px] text-slate-500 group-hover:text-slate-800 flex items-center justify-between">
                    <span className="font-medium">{dim.status}</span>
                    <ArrowRight className="w-2.5 h-2.5 transition-transform group-hover:translate-x-0.5" />
                  </div>
                </button>
              );
            })}
          </div>
        </div>

        {/* Key Findings & Recommendations Split */}
        <div className="grid grid-cols-1 lg:grid-cols-2 gap-4 mt-6 pt-6 border-t border-slate-100">
          
          {/* Key Findings */}
          <div className="bg-slate-50 border border-slate-200 rounded-lg p-4">
            <h3 className="text-xs font-bold uppercase tracking-wider text-slate-700 mb-2.5 flex items-center space-x-1.5 font-mono">
              <CheckCircle2 className="w-4 h-4 text-emerald-600" />
              <span>Key Audit Findings</span>
            </h3>
            <ul className="space-y-2">
              {keyFindings.slice(0, 4).map((finding, idx) => (
                <li key={idx} className="text-xs text-slate-700 flex items-start space-x-2 leading-relaxed">
                  <span className="w-1.5 h-1.5 rounded-full bg-slate-400 mt-1.5 shrink-0" />
                  <span>{finding}</span>
                </li>
              ))}
            </ul>
          </div>

          {/* Governance Recommendation */}
          <div className="bg-slate-50 border border-slate-200 rounded-lg p-4 flex flex-col justify-between">
            <div>
              <h3 className="text-xs font-bold uppercase tracking-wider text-slate-700 mb-2 flex items-center space-x-1.5 font-mono">
                <ShieldCheck className="w-4 h-4 text-slate-700" />
                <span>Governance Sign-Off Recommendation</span>
              </h3>
              <p className="text-xs text-slate-700 font-medium leading-relaxed">
                {recommendation}
              </p>
            </div>

            <div className="pt-3 mt-2 border-t border-slate-200/60 flex items-center justify-between text-[11px] text-slate-500">
              <span>Framework: <strong>Federal Reserve SR 11-7 / EU AI Act</strong></span>
              <button
                onClick={() => onNavigateSection('reports')}
                className="font-semibold text-slate-800 hover:text-slate-950 transition"
              >
                View Regulatory Certificate →
              </button>
            </div>
          </div>

        </div>

      </div>

    </div>
  );
};
