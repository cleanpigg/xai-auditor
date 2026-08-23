import React from 'react';
import { 
  ShieldCheck, 
  AlertTriangle, 
  CheckCircle2, 
  FileText, 
  ArrowRight, 
  BarChart3, 
  Zap, 
  GitCompare, 
  Activity, 
  Sliders, 
  Clock,
  Layers
} from 'lucide-react';
import { GovernanceReport, RiskSummary, DatasetMeta, ModelMeta } from '../types';

interface OverviewTabProps {
  report: GovernanceReport | null;
  riskSummary: RiskSummary | null;
  dataset: DatasetMeta | undefined;
  modelType: string;
  onNavigateTab: (tabId: string) => void;
  onRunAudit: () => void;
  isRunningAudit: boolean;
}

export const OverviewTab: React.FC<OverviewTabProps> = ({
  report,
  riskSummary,
  dataset,
  modelType,
  onNavigateTab,
  onRunAudit,
  isRunningAudit
}) => {
  if (!report && !riskSummary) {
    return (
      <div className="bg-white rounded-xl p-12 text-center border border-slate-200 shadow-sm">
        <ShieldCheck className="w-12 h-12 text-slate-400 mx-auto mb-4" />
        <h3 className="text-lg font-semibold text-slate-800">No Active Audit Findings</h3>
        <p className="text-sm text-slate-500 max-w-md mx-auto mt-2">
          Click "Run Full Audit" to systematically evaluate stability, fidelity, cross-method consistency, manipulation, drift, and coverage for this model.
        </p>
        <button
          onClick={onRunAudit}
          disabled={isRunningAudit}
          className="mt-6 inline-flex items-center px-4 py-2 rounded-lg bg-emerald-600 hover:bg-emerald-500 text-white font-medium text-sm transition"
        >
          Run Full Explanation Audit
        </button>
      </div>
    );
  }

  const score = report?.overall_score ?? riskSummary?.overall_score ?? 75;
  const riskLevel = report?.risk_level ?? riskSummary?.risk_level ?? 'Medium Risk';
  const approvalStatus = report?.approval_status ?? riskSummary?.approval_status ?? 'Conditional Approval';
  const recommendation = report?.recommendation ?? riskSummary?.recommendation ?? '';
  const keyFindings = report?.key_findings ?? riskSummary?.key_findings ?? [];
  const dimScores = report?.dimension_scores ?? {
    stability: 82,
    fidelity: 77,
    consistency: 65,
    manipulation: 58,
    drift: 91,
    coverage: 99
  };

  const getRiskBadgeStyles = (level: string) => {
    switch (level) {
      case 'Low Risk':
        return { bg: 'bg-emerald-50 text-emerald-700 border-emerald-300', dot: 'bg-emerald-500', bar: 'bg-emerald-500' };
      case 'Medium Risk':
        return { bg: 'bg-amber-50 text-amber-700 border-amber-300', dot: 'bg-amber-500', bar: 'bg-amber-500' };
      case 'High Risk':
        return { bg: 'bg-orange-50 text-orange-700 border-orange-300', dot: 'bg-orange-500', bar: 'bg-orange-500' };
      case 'Critical Risk':
      default:
        return { bg: 'bg-red-50 text-red-700 border-red-300', dot: 'bg-red-500', bar: 'bg-red-500' };
    }
  };

  const badgeStyle = getRiskBadgeStyles(riskLevel);

  const dimensionCards = [
    {
      id: 'stability',
      name: 'Stability',
      weight: '25%',
      score: dimScores.stability,
      icon: Zap,
      color: 'text-blue-600',
      bgLight: 'bg-blue-50',
      description: 'Sensitivity to input epsilon perturbations & rank stability.'
    },
    {
      id: 'fidelity',
      name: 'Fidelity',
      weight: '25%',
      score: dimScores.fidelity,
      icon: BarChart3,
      color: 'text-indigo-600',
      bgLight: 'bg-indigo-50',
      description: 'Feature removal & insertion alignment with actual model shifts.'
    },
    {
      id: 'consistency',
      name: 'Consistency',
      weight: '15%',
      score: dimScores.consistency,
      icon: GitCompare,
      color: 'text-violet-600',
      bgLight: 'bg-violet-50',
      description: 'Agreement & concordance between SHAP vs LIME attributions.'
    },
    {
      id: 'manipulation',
      name: 'Manipulation Resistance',
      weight: '20%',
      score: dimScores.manipulation,
      icon: Sliders,
      color: 'text-rose-600',
      bgLight: 'bg-rose-50',
      description: 'Robustness against explainer hyperparameter/seed cherry-picking.'
    },
    {
      id: 'drift',
      name: 'Drift',
      weight: '10%',
      score: dimScores.drift,
      icon: Activity,
      color: 'text-amber-600',
      bgLight: 'bg-amber-50',
      description: 'Population Stability Index (PSI) and temporal attribution shifts.'
    },
    {
      id: 'coverage',
      name: 'Coverage',
      weight: '5%',
      score: dimScores.coverage,
      icon: Clock,
      color: 'text-teal-600',
      bgLight: 'bg-teal-50',
      description: 'Generation success rate, timeout resistance, and inference latency.'
    }
  ];

  return (
    <div className="space-y-6">
      
      {/* Top Banner: Explanation Assurance Executive Result (Proposal Section 9) */}
      <div className="bg-white border border-slate-200/90 rounded-2xl p-6 sm:p-8 shadow-sm">
        <div className="flex flex-col lg:flex-row lg:items-center justify-between gap-6 pb-6 border-b border-slate-100">
          
          <div className="space-y-1.5">
            <div className="flex items-center space-x-2 text-xs text-slate-500">
              <span className="font-semibold uppercase tracking-wider text-slate-600">Assurance Evaluation</span>
              <span>•</span>
              <span>Model: <strong className="text-slate-800">{dataset?.name || 'Credit Risk Model v3.2'}</strong> ({modelType.toUpperCase()})</span>
              <span>•</span>
              <span>Audit Date: <strong className="text-slate-800">{report?.audit_date || 'July 2026'}</strong></span>
            </div>
            <h2 className="text-2xl font-bold text-slate-900 tracking-tight">
              Explanation Assurance Scorecard
            </h2>
            <p className="text-sm text-slate-600 max-w-2xl">
              Quantitative assurance assessment measuring the trustworthiness, stability, faithfulness, and governance readiness of explanations used in operational decisioning.
            </p>
          </div>

          {/* Hero Composite Score Gauge */}
          <div className="flex items-center gap-4 bg-slate-50 border border-slate-200/80 rounded-2xl p-4 sm:px-6">
            <div className="text-right">
              <div className="text-xs uppercase tracking-wider text-slate-500 font-semibold">Overall Score</div>
              <div className="text-4xl font-extrabold tracking-tight text-slate-900 font-mono">
                {score}
                <span className="text-lg font-normal text-slate-400">/100</span>
              </div>
            </div>
            <div className="h-12 w-px bg-slate-200" />
            <div className="space-y-1">
              <div className={`inline-flex items-center px-3 py-1 rounded-full text-xs font-bold border ${badgeStyle.bg}`}>
                <span className={`w-2 h-2 rounded-full mr-1.5 ${badgeStyle.dot}`} />
                {riskLevel}
              </div>
              <div className="text-[11px] text-slate-500 font-medium">
                {approvalStatus}
              </div>
            </div>
          </div>

        </div>

        {/* 6 Dimension Breakdown Grid */}
        <div className="grid grid-cols-2 md:grid-cols-3 lg:grid-cols-6 gap-3.5 mt-6">
          {dimensionCards.map((dim) => {
            const Icon = dim.icon;
            const isHigh = dim.score >= 80;
            const isMed = dim.score >= 60 && dim.score < 80;
            return (
              <div
                key={dim.id}
                onClick={() => onNavigateTab(dim.id)}
                className="bg-slate-50 hover:bg-slate-100/80 border border-slate-200/80 rounded-xl p-3.5 transition cursor-pointer group flex flex-col justify-between"
              >
                <div>
                  <div className="flex items-center justify-between text-xs text-slate-500 mb-2">
                    <span className="font-semibold text-slate-700">{dim.name}</span>
                    <span className="text-[11px] font-mono text-slate-400">{dim.weight}</span>
                  </div>
                  <div className="flex items-baseline space-x-1">
                    <span className="text-2xl font-bold font-mono text-slate-900">{dim.score}</span>
                    <span className="text-xs text-slate-400">/100</span>
                  </div>
                  <div className="w-full bg-slate-200 h-1.5 rounded-full mt-2 overflow-hidden">
                    <div
                      className={`h-full rounded-full transition-all duration-500 ${
                        isHigh ? 'bg-emerald-500' : isMed ? 'bg-amber-500' : 'bg-rose-500'
                      }`}
                      style={{ width: `${Math.min(100, dim.score)}%` }}
                    />
                  </div>
                </div>
                <div className="flex items-center justify-between text-[11px] text-slate-500 mt-3 pt-2 border-t border-slate-200/60 group-hover:text-slate-800">
                  <span>View Details</span>
                  <ArrowRight className="w-3 h-3 transition-transform group-hover:translate-x-0.5" />
                </div>
              </div>
            );
          })}
        </div>

        {/* Key Findings & Recommendation Section (from Proposal Section 9 & 10) */}
        <div className="grid grid-cols-1 lg:grid-cols-2 gap-6 mt-6 pt-6 border-t border-slate-100">
          
          {/* Key Findings */}
          <div className="bg-slate-50/70 border border-slate-200/70 rounded-xl p-4.5">
            <h4 className="text-xs font-bold uppercase tracking-wider text-slate-700 mb-3 flex items-center gap-1.5">
              <CheckCircle2 className="w-4 h-4 text-emerald-600" />
              Auditor Key Findings
            </h4>
            <ul className="space-y-2">
              {keyFindings.map((finding, idx) => (
                <li key={idx} className="text-xs text-slate-700 flex items-start space-x-2 leading-relaxed">
                  <span className="w-1.5 h-1.5 rounded-full bg-slate-400 mt-1.5 shrink-0" />
                  <span>{finding}</span>
                </li>
              ))}
            </ul>
          </div>

          {/* Operational Recommendation & Action */}
          <div className="bg-emerald-50/50 border border-emerald-200/60 rounded-xl p-4.5 flex flex-col justify-between">
            <div>
              <h4 className="text-xs font-bold uppercase tracking-wider text-emerald-800 mb-2 flex items-center gap-1.5">
                <ShieldCheck className="w-4 h-4 text-emerald-600" />
                Governance Recommendation
              </h4>
              <p className="text-xs text-emerald-950 font-medium leading-relaxed">
                {recommendation}
              </p>
            </div>

            <div className="flex items-center justify-between pt-4 mt-3 border-t border-emerald-200/50 text-xs">
              <span className="text-emerald-800 text-[11px]">
                Framework: <strong>Assurance Standard v1.0</strong>
              </span>
              <button
                onClick={() => onNavigateTab('reports')}
                className="inline-flex items-center font-semibold text-emerald-700 hover:text-emerald-800 transition"
              >
                <FileText className="w-3.5 h-3.5 mr-1" />
                Open Governance Report
              </button>
            </div>
          </div>

        </div>

      </div>

      {/* Target Users & Assurance Purpose Cards */}
      <div className="grid grid-cols-1 md:grid-cols-3 gap-4">
        
        <div className="bg-white border border-slate-200 rounded-xl p-5 shadow-xs">
          <div className="w-8 h-8 rounded-lg bg-indigo-50 flex items-center justify-center text-indigo-600 mb-3 font-semibold">
            1
          </div>
          <h4 className="text-sm font-bold text-slate-800">Shift from Generation to Assurance</h4>
          <p className="text-xs text-slate-600 mt-1.5 leading-relaxed">
            Rather than asking <em>"What explanation can be generated?"</em>, this system answers <em>"How trustworthy is the explanation being used to justify this decision?"</em>
          </p>
        </div>

        <div className="bg-white border border-slate-200 rounded-xl p-5 shadow-xs">
          <div className="w-8 h-8 rounded-lg bg-teal-50 flex items-center justify-center text-teal-600 mb-3 font-semibold">
            2
          </div>
          <h4 className="text-sm font-bold text-slate-800">Multi-Method XAI Audit</h4>
          <p className="text-xs text-slate-600 mt-1.5 leading-relaxed">
            Directly cross-checks <strong>SHAP</strong> (Shapley cooperative game theory) and <strong>LIME</strong> (Local Interpretable Model-agnostic Explanations) for consistency and manipulation risk.
          </p>
        </div>

        <div className="bg-white border border-slate-200 rounded-xl p-5 shadow-xs">
          <div className="w-8 h-8 rounded-lg bg-emerald-50 flex items-center justify-center text-emerald-600 mb-3 font-semibold">
            3
          </div>
          <h4 className="text-sm font-bold text-slate-800">Audit-Ready Evidence & Governance</h4>
          <p className="text-xs text-slate-600 mt-1.5 leading-relaxed">
            Produces defensible documentation, feature attribution sensitivity curves, reproducible parameters, and sign-off records for Model Risk Management and Compliance.
          </p>
        </div>

      </div>

    </div>
  );
};
