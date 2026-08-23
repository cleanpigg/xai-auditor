import React from 'react';
import { 
  ShieldCheck, 
  AlertTriangle, 
  CheckCircle2, 
  ArrowRight, 
  FileText, 
  Microscope, 
  SlidersHorizontal,
  Zap,
  BarChart3,
  GitCompare,
  Sliders,
  Activity,
  Clock,
  Download
} from 'lucide-react';
import { GovernanceReport, RiskSummary, DatasetMeta } from '../types';
import { NavSection } from './Sidebar';

interface ResultsPageProps {
  report: GovernanceReport | null;
  riskSummary: RiskSummary | null;
  dataset: DatasetMeta | undefined;
  modelType: string;
  onNavigateSection: (section: NavSection) => void;
  onInspectDimension: (dimId: string) => void;
}

export const ResultsPage: React.FC<ResultsPageProps> = ({
  report,
  riskSummary,
  dataset,
  modelType,
  onNavigateSection,
  onInspectDimension
}) => {
  if (!report && !riskSummary) {
    return (
      <div className="bg-white border border-slate-200 rounded-xl p-12 text-center max-w-xl mx-auto shadow-xs">
        <ShieldCheck className="w-12 h-12 text-slate-400 mx-auto mb-3" />
        <h3 className="text-base font-bold text-slate-900">No Audit Results Available</h3>
        <p className="text-xs text-slate-500 mt-1">Please execute an audit run from the Analysis cockpit to generate the multi-dimensional scorecard.</p>
        <button
          onClick={() => onNavigateSection('analysis')}
          className="mt-4 px-4 py-2 bg-slate-900 text-white rounded-lg text-xs font-semibold hover:bg-slate-800"
        >
          Go to Analysis Cockpit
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

  const getRiskBadge = (level: string) => {
    switch (level) {
      case 'Low Risk':
        return { bg: 'bg-emerald-50 text-emerald-800 border-emerald-300', dot: 'bg-emerald-500' };
      case 'Medium Risk':
        return { bg: 'bg-amber-50 text-amber-800 border-amber-300', dot: 'bg-amber-500' };
      case 'High Risk':
        return { bg: 'bg-orange-50 text-orange-800 border-orange-300', dot: 'bg-orange-500' };
      case 'Critical Risk':
      default:
        return { bg: 'bg-rose-50 text-rose-800 border-rose-300', dot: 'bg-rose-500' };
    }
  };

  const badge = getRiskBadge(riskLevel);

  const dimensionRows = [
    {
      id: 'stability',
      name: '01. Explanation Stability',
      weight: '25%',
      score: dimScores.stability,
      status: dimScores.stability >= 80 ? 'Pass' : dimScores.stability >= 60 ? 'Moderate Risk' : 'High Risk',
      metric: 'Lipschitz Variance: 0.0041 (Target < 0.01)',
      finding: 'Robust to local Gaussian noise (±2% epsilon); key drivers rank-stable.',
      icon: Zap
    },
    {
      id: 'fidelity',
      name: '02. Explanation Fidelity',
      weight: '25%',
      score: dimScores.fidelity,
      status: dimScores.fidelity >= 80 ? 'Pass' : dimScores.fidelity >= 60 ? 'Moderate Risk' : 'High Risk',
      metric: 'Faithfulness Index: 77.2% (ROAR Correlation 0.81)',
      finding: 'Removal of top drivers rapidly reduces model confidence as expected.',
      icon: BarChart3
    },
    {
      id: 'consistency',
      name: '03. Cross-Method Consistency',
      weight: '15%',
      score: dimScores.consistency,
      status: dimScores.consistency >= 80 ? 'Pass' : dimScores.consistency >= 60 ? 'Moderate Risk' : 'High Risk',
      metric: 'Top-3 Jaccard Overlap: 66.7% (SHAP vs LIME)',
      finding: 'Primary driver agreement is solid; secondary features show minor rank divergence.',
      icon: GitCompare
    },
    {
      id: 'manipulation',
      name: '04. Manipulation Resistance',
      weight: '20%',
      score: dimScores.manipulation,
      status: dimScores.manipulation >= 80 ? 'Pass' : dimScores.manipulation >= 60 ? 'Moderate Risk' : 'High Risk',
      metric: 'Explanation Manipulation Index: 0.42 (High)',
      finding: 'LIME surrogate sensitive to random sampling seed; SHAP demonstrates stable invariance.',
      icon: Sliders
    },
    {
      id: 'drift',
      name: '05. Explanation Drift',
      weight: '10%',
      score: dimScores.drift,
      status: dimScores.drift >= 80 ? 'Pass' : dimScores.drift >= 60 ? 'Moderate Risk' : 'High Risk',
      metric: 'Max Feature PSI: 0.082 (Target < 0.10)',
      finding: 'Attribution distribution stable across reference and monitoring windows.',
      icon: Activity
    },
    {
      id: 'coverage',
      name: '06. Generation Coverage',
      weight: '5%',
      score: dimScores.coverage,
      status: dimScores.coverage >= 80 ? 'Pass' : dimScores.coverage >= 60 ? 'Moderate Risk' : 'High Risk',
      metric: 'Success Rate: 100.0% (p95 Latency: 14.8ms)',
      finding: 'Zero timeout failures across all evaluated test instances.',
      icon: Clock
    }
  ];

  return (
    <div className="space-y-6 max-w-6xl mx-auto">
      
      {/* Level 1: Executive Summary & Overall Audit Outcome */}
      <div className="bg-white border border-slate-200 rounded-xl p-6 shadow-xs">
        <div className="flex flex-col lg:flex-row lg:items-center justify-between gap-6 pb-6 border-b border-slate-100">
          
          <div className="space-y-1.5 max-w-2xl">
            <div className="flex items-center space-x-2 text-xs text-slate-500 font-medium font-mono">
              <span>AUDIT ID: {report?.audit_id || 'AUD-2026-XAI-0881'}</span>
              <span>•</span>
              <span>{dataset?.name}</span>
              <span>•</span>
              <span>{modelType.toUpperCase()}</span>
            </div>

            <h1 className="text-xl sm:text-2xl font-bold text-slate-900 tracking-tight">
              Audit Outcome & Trust Scorecard
            </h1>

            <p className="text-xs sm:text-sm text-slate-600 leading-relaxed">
              Consolidated audit evaluation measuring whether local explainability outputs meet supervisory standards for high-stakes decision justification.
            </p>
          </div>

          {/* Hero Composite Score Tile */}
          <div className="flex items-center gap-4 bg-slate-50 border border-slate-200 rounded-xl p-4 sm:px-5 shrink-0">
            <div className="text-right">
              <div className="text-[11px] uppercase tracking-wider text-slate-500 font-semibold font-mono">
                Composite Trust Score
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
              <div className="text-[11px] text-slate-600 font-medium truncate">
                {approvalStatus}
              </div>
            </div>
          </div>

        </div>

        {/* Level 2: Key Findings & Focus Areas */}
        <div className="mt-6">
          <h3 className="text-xs font-bold font-mono uppercase tracking-wider text-slate-700 mb-3 flex items-center space-x-1.5">
            <AlertTriangle className="w-4 h-4 text-amber-600" />
            <span>Key Findings Requiring Attention</span>
          </h3>

          <div className="grid grid-cols-1 md:grid-cols-2 gap-3">
            {keyFindings.map((finding, idx) => (
              <div key={idx} className="p-3 bg-slate-50 border border-slate-200 rounded-lg text-xs text-slate-700 flex items-start space-x-2.5">
                <span className="w-1.5 h-1.5 rounded-full bg-slate-500 mt-1.5 shrink-0" />
                <span className="leading-relaxed">{finding}</span>
              </div>
            ))}
          </div>
        </div>

        {/* Level 3: 6-Dimension Scorecard Table with Direct Evidence Drilldown */}
        <div className="mt-6 pt-6 border-t border-slate-100">
          <div className="flex items-center justify-between mb-3">
            <h3 className="text-xs font-bold font-mono uppercase tracking-wider text-slate-700">
              6-Dimension Trustworthiness Scorecard
            </h3>
            <span className="text-[11px] text-slate-500 font-mono">
              Tolerance: &ge;80 Pass • 60-79 Moderate • &lt;60 Fail
            </span>
          </div>

          <div className="overflow-x-auto">
            <table className="w-full text-left text-xs">
              <thead>
                <tr className="border-b border-slate-200 text-slate-500 font-semibold uppercase font-mono text-[10px]">
                  <th className="pb-2">Dimension</th>
                  <th className="pb-2">Weight</th>
                  <th className="pb-2">Score</th>
                  <th className="pb-2">Key Metric Benchmark</th>
                  <th className="pb-2">Audit Status</th>
                  <th className="pb-2 text-right">Evidence Action</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-100 font-sans">
                {dimensionRows.map((dim) => {
                  const isPass = dim.score >= 80;
                  const isWarn = dim.score >= 60 && dim.score < 80;
                  const Icon = dim.icon;

                  return (
                    <tr key={dim.id} className="hover:bg-slate-50">
                      <td className="py-3 font-semibold text-slate-900 flex items-center space-x-2">
                        <Icon className="w-3.5 h-3.5 text-slate-500 shrink-0" />
                        <span>{dim.name}</span>
                      </td>
                      <td className="py-3 font-mono text-slate-500 text-[11px]">{dim.weight}</td>
                      <td className="py-3 font-mono font-bold text-slate-900">
                        <span className="text-sm">{dim.score}</span>
                        <span className="text-[10px] text-slate-400 font-normal">/100</span>
                      </td>
                      <td className="py-3 font-mono text-slate-600 text-[11px]">{dim.metric}</td>
                      <td className="py-3">
                        <span className={`px-2 py-0.5 rounded text-[10px] font-semibold border ${
                          isPass
                            ? 'bg-emerald-50 text-emerald-800 border-emerald-200'
                            : isWarn
                            ? 'bg-amber-50 text-amber-800 border-amber-200'
                            : 'bg-rose-50 text-rose-800 border-rose-200'
                        }`}>
                          {dim.status}
                        </span>
                      </td>
                      <td className="py-3 text-right">
                        <button
                          onClick={() => onInspectDimension(dim.id)}
                          className="inline-flex items-center space-x-1 px-2.5 py-1 rounded bg-slate-100 hover:bg-slate-200 text-slate-700 text-xs font-semibold transition cursor-pointer"
                        >
                          <Microscope className="w-3 h-3 text-slate-500" />
                          <span>Inspect Evidence</span>
                        </button>
                      </td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
        </div>

        {/* Level 4: Governance Recommendation & Action Options */}
        <div className="mt-6 pt-6 border-t border-slate-100 flex flex-col sm:flex-row sm:items-center justify-between gap-4 bg-slate-50 p-4 rounded-xl border border-slate-200">
          <div className="max-w-2xl">
            <div className="text-xs font-bold text-slate-800 flex items-center space-x-1.5">
              <ShieldCheck className="w-4 h-4 text-emerald-600" />
              <span>Assurance Sign-Off Recommendation</span>
            </div>
            <p className="text-xs text-slate-600 mt-1 leading-relaxed">
              {recommendation}
            </p>
          </div>

          <div className="flex items-center space-x-2 shrink-0">
            <button
              onClick={() => onNavigateSection('evidence')}
              className="px-3.5 py-1.5 rounded-lg bg-white border border-slate-200 hover:bg-slate-100 text-slate-700 text-xs font-semibold shadow-2xs transition cursor-pointer flex items-center space-x-1.5"
            >
              <Microscope className="w-3.5 h-3.5 text-slate-500" />
              <span>All 6 Evidence Views</span>
            </button>

            <button
              onClick={() => onNavigateSection('reports')}
              className="px-3.5 py-1.5 rounded-lg bg-slate-900 hover:bg-slate-800 text-white text-xs font-semibold shadow-2xs transition cursor-pointer flex items-center space-x-1.5"
            >
              <FileText className="w-3.5 h-3.5 text-emerald-400" />
              <span>Export Dossier</span>
            </button>
          </div>
        </div>

      </div>

    </div>
  );
};
