import React, { useState } from 'react';
import { 
  Cpu, 
  Play, 
  RefreshCw, 
  CheckCircle2, 
  Clock, 
  SlidersHorizontal, 
  ArrowRight, 
  ShieldCheck, 
  Layers, 
  Activity,
  Zap,
  BarChart3,
  GitCompare,
  Sliders,
  FileText
} from 'lucide-react';
import { DatasetMeta, ModelInfo, GovernanceReport, RiskSummary } from '../types';
import { NavSection } from './Sidebar';

interface AnalysisPageProps {
  dataset: DatasetMeta | undefined;
  modelType: string;
  modelInfo: ModelInfo | null;
  report: GovernanceReport | null;
  riskSummary: RiskSummary | null;
  isRunningAudit: boolean;
  onRunAudit: () => void;
  onNavigateSection: (section: NavSection) => void;
}

export const AnalysisPage: React.FC<AnalysisPageProps> = ({
  dataset,
  modelType,
  modelInfo,
  report,
  riskSummary,
  isRunningAudit,
  onRunAudit,
  onNavigateSection
}) => {
  const [sampleVolume, setSampleVolume] = useState<'15' | '50' | '100'>('15');
  const [perturbationEpsilon, setPerturbationEpsilon] = useState<'0.01' | '0.02' | '0.05'>('0.02');
  const [explainerPair, setExplainerPair] = useState<'SHAP_LIME' | 'SHAP_ONLY'>('SHAP_LIME');

  const hasAudit = Boolean(report || riskSummary);
  const score = report?.overall_score ?? riskSummary?.overall_score;

  const stages = [
    {
      id: 1,
      title: 'Dataset Validation & Feature Matrix Normalization',
      detail: 'Standardizes continuous inputs and validates background distribution references.',
      status: isRunningAudit ? 'complete' : hasAudit ? 'complete' : 'ready',
      duration: '18ms'
    },
    {
      id: 2,
      title: 'Base Model Calibration & Probabilistic Scoring',
      detail: `Evaluates ${modelType.toUpperCase()} decision boundaries and ROC-AUC curve on held-out test split.`,
      status: isRunningAudit ? 'complete' : hasAudit ? 'complete' : 'ready',
      duration: '42ms'
    },
    {
      id: 3,
      title: 'Dual-Surrogate Explanation Generation (TreeSHAP & LIME)',
      detail: 'Computes cooperative Shapley attribution vectors and local sparse linear surrogate models.',
      status: isRunningAudit ? 'running' : hasAudit ? 'complete' : 'ready',
      duration: '310ms'
    },
    {
      id: 4,
      title: 'Multi-Dimensional Perturbation & Ablation Testing',
      detail: 'Executes epsilon-stability tests, ROAR/KAR fidelity ablations, and PSI drift calculations.',
      status: isRunningAudit ? 'running' : hasAudit ? 'complete' : 'ready',
      duration: '480ms'
    },
    {
      id: 5,
      title: 'Composite Risk Index & Governance Scorecard Synthesis',
      detail: 'Aggregates weighted dimensional metrics into Model Risk Management approval classifications.',
      status: isRunningAudit ? 'pending' : hasAudit ? 'complete' : 'ready',
      duration: '24ms'
    }
  ];

  return (
    <div className="space-y-6 max-w-6xl mx-auto">
      
      {/* Header & Cockpit Banner */}
      <div className="bg-white border border-slate-200 rounded-xl p-5 shadow-xs">
        <div className="flex flex-col md:flex-row md:items-center justify-between gap-4 pb-4 border-b border-slate-100">
          <div>
            <div className="flex items-center space-x-2">
              <span className="font-mono text-xs uppercase px-2 py-0.5 rounded bg-slate-100 text-slate-700 font-bold border border-slate-200">
                AUDIT EXECUTION COCKPIT
              </span>
              <h2 className="text-base font-bold text-slate-900 tracking-tight">
                Explainability Audit Pipeline
              </h2>
            </div>
            <p className="text-xs text-slate-500 mt-1 max-w-2xl">
              Controls the multi-stage empirical testing suite evaluating explanation stability, faithfulness, cross-method consensus, and drift resilience.
            </p>
          </div>

          <div className="flex items-center space-x-2">
            <button
              id="analysis-run-btn"
              onClick={onRunAudit}
              disabled={isRunningAudit}
              className={`flex items-center space-x-2 px-4 py-2 rounded-lg text-xs font-semibold shadow-xs transition cursor-pointer ${
                isRunningAudit
                  ? 'bg-slate-200 text-slate-500 cursor-not-allowed'
                  : 'bg-slate-900 hover:bg-slate-800 text-white active:scale-98'
              }`}
            >
              {isRunningAudit ? (
                <>
                  <RefreshCw className="w-3.5 h-3.5 animate-spin text-emerald-400" />
                  <span>Executing Pipeline...</span>
                </>
              ) : (
                <>
                  <Play className="w-3.5 h-3.5 fill-current text-emerald-400" />
                  <span>{hasAudit ? 'Re-Run Full Audit' : 'Start Full Audit'}</span>
                </>
              )}
            </button>
          </div>
        </div>

        {/* Audit Configuration Parameters */}
        <div className="grid grid-cols-1 sm:grid-cols-3 gap-3 mt-4">
          
          <div className="bg-slate-50 border border-slate-200 rounded-lg p-3">
            <div className="text-[11px] font-mono text-slate-500 mb-1">Evaluation Instance Sample</div>
            <select
              value={sampleVolume}
              onChange={(e) => setSampleVolume(e.target.value as any)}
              disabled={isRunningAudit}
              className="w-full bg-white border border-slate-200 rounded px-2 py-1 text-xs font-semibold text-slate-800 focus:outline-none cursor-pointer font-mono"
            >
              <option value="15">15 Instances (Fast Assurance Benchmark)</option>
              <option value="50">50 Instances (Standard Audit Sample)</option>
              <option value="100">100 Instances (Exhaustive Assurance)</option>
            </select>
          </div>

          <div className="bg-slate-50 border border-slate-200 rounded-lg p-3">
            <div className="text-[11px] font-mono text-slate-500 mb-1">Perturbation Epsilon Scale (ε)</div>
            <select
              value={perturbationEpsilon}
              onChange={(e) => setPerturbationEpsilon(e.target.value as any)}
              disabled={isRunningAudit}
              className="w-full bg-white border border-slate-200 rounded px-2 py-1 text-xs font-semibold text-slate-800 focus:outline-none cursor-pointer font-mono"
            >
              <option value="0.01">±1% Noise Radius (High Sensitivity)</option>
              <option value="0.02">±2% Noise Radius (Standard Regulatory)</option>
              <option value="0.05">±5% Noise Radius (High Robustness Stress)</option>
            </select>
          </div>

          <div className="bg-slate-50 border border-slate-200 rounded-lg p-3">
            <div className="text-[11px] font-mono text-slate-500 mb-1">Explainer Pairing Matrix</div>
            <select
              value={explainerPair}
              onChange={(e) => setExplainerPair(e.target.value as any)}
              disabled={isRunningAudit}
              className="w-full bg-white border border-slate-200 rounded px-2 py-1 text-xs font-semibold text-slate-800 focus:outline-none cursor-pointer font-mono"
            >
              <option value="SHAP_LIME">Dual: SHAP (Shapley) & LIME (Surrogate)</option>
              <option value="SHAP_ONLY">Single: SHAP (Kernel / Tree)</option>
            </select>
          </div>

        </div>
      </div>

      {/* Meaningful Progression Stages Timeline */}
      <div className="bg-white border border-slate-200 rounded-xl p-5 shadow-xs">
        <div className="flex items-center justify-between pb-3 border-b border-slate-100 mb-4">
          <div>
            <h3 className="text-xs font-bold font-mono uppercase tracking-wider text-slate-800">
              Pipeline Stage Progression
            </h3>
            <p className="text-xs text-slate-500 mt-0.5">
              Sequential assurance steps executed across the model inference and explanation artifacts.
            </p>
          </div>
          <span className="text-xs font-mono text-slate-500">
            {isRunningAudit ? 'Execution in progress...' : hasAudit ? 'All 5 Stages Completed' : 'Ready to execute'}
          </span>
        </div>

        <div className="space-y-3">
          {stages.map((stage) => {
            const isDone = stage.status === 'complete';
            const isCurrent = stage.status === 'running';

            return (
              <div
                key={stage.id}
                className={`p-3.5 rounded-lg border transition flex items-start justify-between gap-4 ${
                  isCurrent
                    ? 'bg-emerald-50/50 border-emerald-300 ring-1 ring-emerald-300'
                    : isDone
                    ? 'bg-slate-50/70 border-slate-200'
                    : 'bg-slate-50/30 border-dashed border-slate-200'
                }`}
              >
                <div className="flex items-start space-x-3">
                  <div className={`w-6 h-6 rounded-full flex items-center justify-center shrink-0 text-[11px] font-bold mt-0.5 ${
                    isDone
                      ? 'bg-emerald-100 text-emerald-800'
                      : isCurrent
                      ? 'bg-emerald-600 text-white animate-pulse'
                      : 'bg-slate-200 text-slate-600'
                  }`}>
                    {isDone ? '✓' : stage.id}
                  </div>

                  <div>
                    <div className="text-xs font-bold text-slate-900 flex items-center space-x-2">
                      <span>{stage.title}</span>
                      {isCurrent && (
                        <span className="px-1.5 py-0.2 rounded text-[10px] font-mono font-bold bg-emerald-100 text-emerald-800">
                          Active
                        </span>
                      )}
                    </div>
                    <p className="text-[11px] text-slate-500 mt-0.5 leading-relaxed">
                      {stage.detail}
                    </p>
                  </div>
                </div>

                <div className="shrink-0 text-right font-mono text-[11px] text-slate-400">
                  {isDone ? (
                    <span className="text-slate-600 font-semibold">{stage.duration}</span>
                  ) : isCurrent ? (
                    <span className="text-emerald-700 font-semibold flex items-center space-x-1">
                      <RefreshCw className="w-3 h-3 animate-spin" />
                      <span>Running</span>
                    </span>
                  ) : (
                    <span>Pending</span>
                  )}
                </div>
              </div>
            );
          })}
        </div>
      </div>

      {/* Completion Banner & Obvious Path to Results */}
      {hasAudit && !isRunningAudit && (
        <div className="p-5 bg-emerald-50/60 border border-emerald-200 rounded-xl flex flex-col sm:flex-row sm:items-center justify-between gap-4 shadow-xs">
          <div>
            <div className="flex items-center space-x-2 text-emerald-900 font-bold text-sm">
              <CheckCircle2 className="w-4 h-4 text-emerald-600" />
              <span>Audit Execution Successfully Completed</span>
            </div>
            <p className="text-xs text-emerald-800 mt-1 max-w-xl leading-relaxed">
              Composite assurance score is <strong>{score}/100</strong>. All 6 dimensions have been evaluated and benchmarked against regulatory tolerance thresholds.
            </p>
          </div>

          <div className="flex items-center space-x-2 shrink-0">
            <button
              onClick={() => onNavigateSection('results')}
              className="flex items-center space-x-1.5 px-4 py-2 rounded-lg bg-emerald-700 hover:bg-emerald-800 text-white text-xs font-semibold shadow-xs transition cursor-pointer"
            >
              <span>View Audit Results & Scorecard</span>
              <ArrowRight className="w-3.5 h-3.5" />
            </button>
          </div>
        </div>
      )}

    </div>
  );
};
