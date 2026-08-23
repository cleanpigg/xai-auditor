import React, { useState } from 'react';
import { Sliders, RefreshCw, AlertTriangle, ShieldCheck, HelpCircle, Layers, ArrowRight } from 'lucide-react';
import { ManipulationResult, DatasetMeta } from '../types';
import { runManipulationAudit } from '../api';

interface ManipulationTabProps {
  initialResult: ManipulationResult | null;
  datasetId: string;
  modelType: string;
  dataset: DatasetMeta | undefined;
}

export const ManipulationTab: React.FC<ManipulationTabProps> = ({
  initialResult,
  datasetId,
  modelType,
  dataset
}) => {
  const [result, setResult] = useState<ManipulationResult | null>(initialResult);
  const [loading, setLoading] = useState(false);
  const [activeSubTab, setActiveSubTab] = useState<'lime' | 'shap'>('lime');

  const handleRerun = async () => {
    setLoading(true);
    try {
      const res = await runManipulationAudit(datasetId, modelType, 8);
      setResult(res);
    } catch (e) {
      console.error(e);
    } finally {
      setLoading(false);
    }
  };

  const score = result?.score ?? 72.4;
  const metrics = result?.metrics ?? {
    explanation_manipulation_index: 0.28,
    attribution_variability: 0.0085,
    ranking_instability_score: 0.72,
    lime_emi: 0.32,
    shap_emi: 0.14,
    manipulation_risk_score: 72.4
  };

  const limeConfigs = result?.lime_config_comparison ?? [];
  const shapConfigs = result?.shap_config_comparison ?? [];

  return (
    <div className="space-y-6">
      
      {/* Header & Score Banner */}
      <div className="bg-white border border-slate-200 rounded p-5">
        <div className="flex flex-col md:flex-row md:items-center justify-between gap-4 pb-4 border-b border-slate-100">
          <div>
            <div className="flex items-center space-x-2">
              <span className="font-mono text-xs uppercase px-2 py-0.5 rounded bg-slate-100 text-slate-700 font-bold border border-slate-200">
                DIMENSION 05
              </span>
              <h2 className="text-base font-bold text-slate-900 font-mono tracking-tight">
                MANIPULATION & HYPERPARAMETER SENSITIVITY AUDIT
              </h2>
            </div>
            <p className="text-xs text-slate-500 mt-1 max-w-2xl leading-relaxed">
              Quantifies whether explanations can be cherry-picked or manipulated through non-model explainer hyperparameters (e.g. LIME random seeds, perturbation kernel width, SHAP background reference selection).
            </p>
          </div>

          <button
            onClick={handleRerun}
            disabled={loading}
            className="flex items-center space-x-1.5 px-3 py-1.5 rounded bg-slate-900 hover:bg-slate-800 text-white text-xs font-semibold shadow-xs transition"
          >
            <RefreshCw className={`w-3.5 h-3.5 ${loading ? 'animate-spin' : ''}`} />
            <span>Re-Test Dimension</span>
          </button>
        </div>

        {/* 4 Quantitative Benchmark Tiles */}
        <div className="grid grid-cols-2 md:grid-cols-4 gap-4 mt-5">
          
          <div className="bg-slate-50 border border-slate-200 rounded p-4">
            <div className="text-[11px] font-mono text-slate-500 uppercase">Robustness Index (Weight 10%)</div>
            <div className="text-2xl font-bold font-mono text-slate-900 mt-1">
              {score.toFixed(1)}
              <span className="text-xs text-slate-400 font-normal"> / 100</span>
            </div>
            <div className="text-[11px] font-medium mt-1">
              {score >= 80 ? (
                <span className="text-emerald-700 font-medium">✓ Robust Against Cherry-Picking</span>
              ) : score >= 60 ? (
                <span className="text-amber-700 font-medium">⚠ Moderate Config Sensitivity</span>
              ) : (
                <span className="text-rose-700 font-medium">✗ High Manipulation Vulnerability</span>
              )}
            </div>
          </div>

          <div className="bg-slate-50 border border-slate-200 rounded p-4">
            <div className="text-[11px] font-mono text-slate-500 uppercase">Explanation Manipulation Index</div>
            <div className="text-2xl font-bold font-mono text-slate-900 mt-1">
              {metrics.explanation_manipulation_index.toFixed(3)}
            </div>
            <div className="text-[11px] text-slate-500 mt-1 font-mono">
              EMI Range: 0.0 (Robust) to 1.0 (Fragile)
            </div>
          </div>

          <div className="bg-slate-50 border border-slate-200 rounded p-4">
            <div className="text-[11px] font-mono text-slate-500 uppercase">LIME Seed Instability (EMI)</div>
            <div className="text-2xl font-bold font-mono text-slate-900 mt-1">
              {metrics.lime_emi.toFixed(3)}
            </div>
            <div className="text-[11px] text-slate-500 mt-1 font-mono">
              Ranking variance across random seeds
            </div>
          </div>

          <div className="bg-slate-50 border border-slate-200 rounded p-4">
            <div className="text-[11px] font-mono text-slate-500 uppercase">SHAP Background Sensitivity</div>
            <div className="text-2xl font-bold font-mono text-slate-900 mt-1">
              {metrics.shap_emi.toFixed(3)}
            </div>
            <div className="text-[11px] text-slate-500 mt-1 font-mono">
              Variance across reference sample partitions
            </div>
          </div>

        </div>

        {/* Qualitative Finding */}
        <div className="mt-4 p-3 bg-slate-50 border border-slate-200 rounded text-xs text-slate-700 flex items-start space-x-2.5">
          <AlertTriangle className="w-4 h-4 text-amber-600 shrink-0 mt-0.5" />
          <div>
            <strong className="text-slate-900 font-medium">Auditor Finding: </strong>
            {result?.finding || "LIME demonstrates slight ranking variance across random seeds; SHAP exhibits superior determinism across background dataset partitions."}
          </div>
        </div>

      </div>

      {/* Explainer Configuration Sensitivity Matrix */}
      <div className="bg-white border border-slate-200 rounded p-5">
        <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-4 mb-4 pb-2 border-b border-slate-100">
          <div>
            <h3 className="text-xs font-bold font-mono uppercase tracking-wider text-slate-800">
              Explainer Configuration Sensitivity Matrix
            </h3>
            <p className="text-[11px] text-slate-500">
              Examines how changing explainer parameters alters top attributed features for identical inputs
            </p>
          </div>

          {/* Sub Tab Switcher */}
          <div className="flex bg-slate-100 p-0.5 rounded border border-slate-200 text-xs font-mono">
            <button
              onClick={() => setActiveSubTab('lime')}
              className={`px-3 py-1 rounded transition ${activeSubTab === 'lime' ? 'bg-white text-slate-900 font-bold shadow-xs' : 'text-slate-600 hover:text-slate-900'}`}
            >
              LIME Seed & Kernel ({limeConfigs.length} Runs)
            </button>
            <button
              onClick={() => setActiveSubTab('shap')}
              className={`px-3 py-1 rounded transition ${activeSubTab === 'shap' ? 'bg-white text-slate-900 font-bold shadow-xs' : 'text-slate-600 hover:text-slate-900'}`}
            >
              SHAP Background Partition ({shapConfigs.length} Runs)
            </button>
          </div>
        </div>

        {/* Matrix Table */}
        <div className="overflow-x-auto">
          <table className="w-full text-left text-xs">
            <thead>
              <tr className="border-b border-slate-200 text-slate-500 font-semibold uppercase font-mono text-[10px]">
                <th className="pb-2">Hyperparameter Configuration Scenario</th>
                <th className="pb-2">Top-1 Attributed Driver</th>
                <th className="pb-2 text-right">Feature Weight</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-100 font-mono">
              {(activeSubTab === 'lime' ? limeConfigs : shapConfigs).map((cfg, idx) => {
                const topDisplayName = dataset?.feature_display_names?.[cfg.top_feature] || cfg.top_feature;
                const topVal = cfg.attributions[cfg.top_feature] || 0;
                return (
                  <tr key={idx} className="hover:bg-slate-50">
                    <td className="py-2.5 font-semibold text-slate-800 flex items-center gap-2">
                      <span className="w-1.5 h-1.5 rounded bg-slate-400" />
                      {cfg.config_name}
                    </td>
                    <td className="py-2.5">
                      <span className="inline-flex px-2 py-0.5 rounded bg-slate-100 font-sans font-medium text-slate-800 border border-slate-200">
                        {topDisplayName}
                      </span>
                    </td>
                    <td className="py-2.5 text-right font-bold text-slate-900">
                      {topVal.toFixed(4)}
                    </td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>

        <div className="mt-4 p-3 bg-slate-50 border border-slate-200 rounded text-xs text-slate-600 flex items-start space-x-2">
          <HelpCircle className="w-4 h-4 text-slate-400 shrink-0 mt-0.5" />
          <div className="text-[11px] leading-relaxed font-sans">
            <strong className="text-slate-800">Compliance Advisory: </strong>
            If random seeds or background sample slices change the reported decision justification for an adverse action notice, an auditor cannot verify non-arbitrary decisions. Lock random seeds in production serving pipelines.
          </div>
        </div>

      </div>

    </div>
  );
};
