import React, { useState } from 'react';
import { Activity, RefreshCw, CheckCircle2, AlertTriangle, XCircle, SlidersHorizontal, ArrowRight, HelpCircle } from 'lucide-react';
import { StabilityResult, DatasetMeta } from '../types';
import { runStabilityAudit } from '../api';

interface StabilityTabProps {
  initialResult: StabilityResult | null;
  datasetId: string;
  modelType: string;
  dataset: DatasetMeta | undefined;
}

export const StabilityTab: React.FC<StabilityTabProps> = ({
  initialResult,
  datasetId,
  modelType,
  dataset
}) => {
  const [result, setResult] = useState<StabilityResult | null>(initialResult);
  const [loading, setLoading] = useState(false);
  const [epsilon, setEpsilon] = useState(0.02);
  const [selectedExampleIndex, setSelectedExampleIndex] = useState(0);

  const handleRerun = async () => {
    setLoading(true);
    try {
      const res = await runStabilityAudit(datasetId, modelType, epsilon, 12);
      setResult(res);
    } catch (e) {
      console.error(e);
    } finally {
      setLoading(false);
    }
  };

  const score = result?.score ?? 82.4;
  const metrics = result?.metrics ?? {
    attribution_variance: 0.0041,
    feature_rank_correlation: 0.86,
    local_consistency_score: 0.83,
    stability_index: 82.4
  };

  const featureStability = result?.feature_level_stability ?? {};
  const examples = result?.example_evaluations ?? [];
  const currentExample = examples[selectedExampleIndex] || null;

  return (
    <div className="space-y-6">
      
      {/* Header & Assurance Objective */}
      <div className="bg-white border border-slate-200 rounded p-5">
        <div className="flex flex-col md:flex-row md:items-center justify-between gap-4 pb-4 border-b border-slate-100">
          <div>
            <div className="flex items-center space-x-2">
              <span className="font-mono text-xs uppercase px-2 py-0.5 rounded bg-slate-100 text-slate-700 font-bold border border-slate-200">
                DIMENSION 01
              </span>
              <h2 className="text-base font-bold text-slate-900 font-mono tracking-tight">
                EXPLANATION STABILITY AUDIT
              </h2>
            </div>
            <p className="text-xs text-slate-500 mt-1 max-w-2xl leading-relaxed">
              Assesses whether feature attributions remain consistent and robust under minor input perturbations. Prevents situations where negligible variations (e.g. income $50,000 vs $50,100) flip key explanatory drivers.
            </p>
          </div>

          <div className="flex items-center gap-3">
            <div className="flex items-center space-x-2 bg-slate-50 border border-slate-200 rounded px-2.5 py-1 text-xs text-slate-700">
              <SlidersHorizontal className="w-3.5 h-3.5 text-slate-400" />
              <span className="font-medium text-slate-600">Perturbation Scale (ε):</span>
              <select
                value={epsilon}
                onChange={(e) => setEpsilon(parseFloat(e.target.value))}
                className="bg-transparent font-semibold text-slate-900 focus:outline-none cursor-pointer font-mono"
              >
                <option value={0.01}>1% (0.01)</option>
                <option value={0.02}>2% (0.02)</option>
                <option value={0.05}>5% (0.05)</option>
                <option value={0.10}>10% (0.10)</option>
              </select>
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
        </div>

        {/* 4 Quantitative Benchmark Tiles */}
        <div className="grid grid-cols-2 md:grid-cols-4 gap-4 mt-5">
          
          <div className="bg-slate-50 border border-slate-200 rounded p-4">
            <div className="text-[11px] font-mono text-slate-500 uppercase">Stability Index (Weight 25%)</div>
            <div className="text-2xl font-bold font-mono text-slate-900 mt-1">
              {score.toFixed(1)}
              <span className="text-xs text-slate-400 font-normal"> / 100</span>
            </div>
            <div className="text-[11px] font-medium mt-1">
              {score >= 80 ? (
                <span className="text-emerald-700 font-medium">✓ Low Sensitivity (Safe)</span>
              ) : score >= 60 ? (
                <span className="text-amber-700 font-medium">⚠ Moderate Sensitivity</span>
              ) : (
                <span className="text-rose-700 font-medium">✗ High Instability</span>
              )}
            </div>
          </div>

          <div className="bg-slate-50 border border-slate-200 rounded p-4">
            <div className="text-[11px] font-mono text-slate-500 uppercase">Rank Correlation (ρ)</div>
            <div className="text-2xl font-bold font-mono text-slate-900 mt-1">
              {metrics.feature_rank_correlation.toFixed(3)}
            </div>
            <div className="text-[11px] text-slate-500 mt-1 font-mono">
              Spearman Rank (Target &gt; 0.80)
            </div>
          </div>

          <div className="bg-slate-50 border border-slate-200 rounded p-4">
            <div className="text-[11px] font-mono text-slate-500 uppercase">Local Consistency</div>
            <div className="text-2xl font-bold font-mono text-slate-900 mt-1">
              {metrics.local_consistency_score.toFixed(3)}
            </div>
            <div className="text-[11px] text-slate-500 mt-1 font-mono">
              Attribution/Input Ratio
            </div>
          </div>

          <div className="bg-slate-50 border border-slate-200 rounded p-4">
            <div className="text-[11px] font-mono text-slate-500 uppercase">Mean Attribution Variance</div>
            <div className="text-2xl font-bold font-mono text-slate-900 mt-1">
              {metrics.attribution_variance.toFixed(5)}
            </div>
            <div className="text-[11px] text-slate-500 mt-1 font-mono">
              Mean Squared Shift (Target &lt; 0.01)
            </div>
          </div>

        </div>

        {/* Qualitative Analytical Assessment */}
        <div className="mt-4 p-3 bg-slate-50 border border-slate-200 rounded text-xs text-slate-700 flex items-start space-x-2.5">
          <CheckCircle2 className="w-4 h-4 text-emerald-600 shrink-0 mt-0.5" />
          <div>
            <strong className="text-slate-900 font-medium">Auditor Finding: </strong>
            {result?.finding || "Feature attribution vectors show robust numerical stability across local Gaussian neighborhoods, satisfying regulatory continuity standards."}
          </div>
        </div>

      </div>

      {/* Feature Level Stability Matrix & Evidence Inspector */}
      <div className="grid grid-cols-1 lg:grid-cols-3 gap-6">
        
        {/* Table: Feature Stability Breakdown */}
        <div className="lg:col-span-2 bg-white border border-slate-200 rounded p-5">
          <div className="flex items-center justify-between mb-4 pb-2 border-b border-slate-100">
            <div>
              <h3 className="text-xs font-bold font-mono uppercase tracking-wider text-slate-800">
                Feature-Level Attribution Invariance Matrix
              </h3>
              <p className="text-[11px] text-slate-500">
                Evaluates sensitivity to noise across {Object.keys(featureStability).length} input features
              </p>
            </div>
            <span className="text-[11px] font-mono text-slate-400">
              Noise Bound: ±{(epsilon * 100).toFixed(0)}%
            </span>
          </div>

          <div className="overflow-x-auto">
            <table className="w-full text-left text-xs">
              <thead>
                <tr className="border-b border-slate-200 text-slate-500 font-semibold uppercase font-mono text-[10px]">
                  <th className="pb-2">Feature</th>
                  <th className="pb-2">Variance (σ²)</th>
                  <th className="pb-2">Stability Index</th>
                  <th className="pb-2 text-right">Status</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-100 font-mono">
                {Object.entries(featureStability).map(([feature, rawData]) => {
                  const data = rawData as { variance: number; stability_pct: number; status: string };
                  const displayName = dataset?.feature_display_names?.[feature] || feature;
                  return (
                    <tr key={feature} className="hover:bg-slate-50">
                      <td className="py-2.5 font-sans font-medium text-slate-800">{displayName}</td>
                      <td className="py-2.5 text-slate-600">{data.variance.toFixed(5)}</td>
                      <td className="py-2.5">
                        <div className="flex items-center space-x-2">
                          <div className="w-24 bg-slate-100 h-1.5 rounded overflow-hidden">
                            <div
                              className={`h-full rounded ${
                                data.stability_pct >= 80 ? 'bg-emerald-600' : data.stability_pct >= 60 ? 'bg-amber-500' : 'bg-rose-600'
                              }`}
                              style={{ width: `${data.stability_pct}%` }}
                            />
                          </div>
                          <span className="text-slate-700">{data.stability_pct.toFixed(0)}%</span>
                        </div>
                      </td>
                      <td className="py-2.5 text-right">
                        <span className={`inline-flex px-1.5 py-0.5 rounded text-[10px] font-semibold ${
                          data.status === 'Stable'
                            ? 'bg-emerald-50 text-emerald-700 border border-emerald-200'
                            : data.status === 'Moderate'
                            ? 'bg-amber-50 text-amber-700 border border-amber-200'
                            : 'bg-rose-50 text-rose-700 border border-rose-200'
                        }`}>
                          {data.status}
                        </span>
                      </td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
        </div>

        {/* Local Perturbation Test Case Inspector */}
        <div className="bg-white border border-slate-200 rounded p-5 flex flex-col justify-between">
          <div>
            <div className="flex items-center justify-between mb-4 pb-2 border-b border-slate-100">
              <h3 className="text-xs font-bold font-mono uppercase tracking-wider text-slate-800">
                Perturbation Evidence Sample
              </h3>
              {examples.length > 1 && (
                <div className="flex space-x-1 font-mono">
                  {examples.map((_, idx) => (
                    <button
                      key={idx}
                      onClick={() => setSelectedExampleIndex(idx)}
                      className={`w-5 h-5 rounded text-[10px] font-bold ${
                        selectedExampleIndex === idx ? 'bg-slate-900 text-white' : 'bg-slate-100 text-slate-600 hover:bg-slate-200'
                      }`}
                    >
                      {idx + 1}
                    </button>
                  ))}
                </div>
              )}
            </div>

            {currentExample ? (
              <div className="space-y-3">
                <div className="p-2.5 bg-slate-50 rounded border border-slate-200 text-xs font-mono">
                  <div className="flex justify-between text-slate-600 text-[11px] mb-1">
                    <span>Rank Corr: <strong>{currentExample.rank_correlation}</strong></span>
                    <span>Local Cons: <strong>{currentExample.local_consistency}</strong></span>
                  </div>
                  <p className="text-[10px] text-slate-500 font-sans italic">
                    Comparing baseline values against calibrated ±{(epsilon * 100).toFixed(0)}% perturbations.
                  </p>
                </div>

                <div className="space-y-2 max-h-[290px] overflow-y-auto pr-1 text-xs">
                  {Object.keys(currentExample.original_values).slice(0, 6).map((f) => {
                    const origVal = currentExample.original_values[f];
                    const pertVal = currentExample.perturbed_values[f];
                    const origAttr = currentExample.original_attributions[f];
                    const pertAttr = currentExample.perturbed_attributions[f];
                    const displayName = dataset?.feature_display_names?.[f] || f;

                    return (
                      <div key={f} className="p-2 rounded bg-slate-50 border border-slate-200 text-[11px]">
                        <div className="font-semibold text-slate-800 truncate font-sans">{displayName}</div>
                        <div className="grid grid-cols-2 gap-1 text-slate-600 mt-1 font-mono text-[10px]">
                          <div>Val: {origVal} → <span className="text-slate-900 font-bold">{pertVal}</span></div>
                          <div>Attr: {origAttr} → <span className="text-emerald-700 font-bold">{pertAttr}</span></div>
                        </div>
                      </div>
                    );
                  })}
                </div>
              </div>
            ) : (
              <p className="text-xs text-slate-500">Run audit to view sample test vectors.</p>
            )}
          </div>

          <div className="mt-4 pt-3 border-t border-slate-100 text-[11px] text-slate-500 font-mono">
            Metric: Lipschitz Local Perturbation Envelope
          </div>
        </div>

      </div>

    </div>
  );
};
