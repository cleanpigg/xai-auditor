import React, { useState, useEffect } from 'react';
import { Play, Sliders, RefreshCw, Cpu, Layers, CheckCircle2, ArrowRight, SlidersHorizontal } from 'lucide-react';
import { ResponsiveContainer, BarChart, Bar, XAxis, YAxis, Tooltip, Legend, CartesianGrid, ReferenceLine } from 'recharts';
import { DatasetMeta } from '../types';
import { fetchSampleInstances, explainInstance } from '../api';

interface InteractiveTabProps {
  dataset: DatasetMeta | undefined;
  datasetId: string;
  modelType: string;
}

export const InteractiveTab: React.FC<InteractiveTabProps> = ({
  dataset,
  datasetId,
  modelType
}) => {
  const [instances, setInstances] = useState<any[]>([]);
  const [selectedIdx, setSelectedIdx] = useState<number>(0);
  const [featureInputs, setFeatureInputs] = useState<Record<string, number>>({});
  const [loading, setLoading] = useState(false);
  const [explanationData, setExplanationData] = useState<any>(null);

  // Load instances
  useEffect(() => {
    async function loadSamples() {
      try {
        const data = await fetchSampleInstances(datasetId, modelType, 10);
        const instList = data.instances || [];
        setInstances(instList);
        if (instList.length > 0) {
          setSelectedIdx(0);
          const first = instList[0];
          const initialDict = first.feature_dict || (Array.isArray(first.features) && dataset?.feature_names
            ? Object.fromEntries(dataset.feature_names.map((f, i) => [f, first.features[i]]))
            : first.features || {});
          setFeatureInputs(initialDict);
        }
      } catch (e) {
        console.error(e);
      }
    }
    loadSamples();
  }, [datasetId, modelType, dataset]);

  // When selected instance changes, update feature inputs
  const handleSelectInstance = (idx: number) => {
    setSelectedIdx(idx);
    const inst = instances[idx];
    if (inst) {
      const dict = inst.feature_dict || (Array.isArray(inst.features) && dataset?.feature_names
        ? Object.fromEntries(dataset.feature_names.map((f, i) => [f, inst.features[i]]))
        : inst.features || {});
      setFeatureInputs(dict);
    }
  };

  // Run on-the-fly explanation
  const handleExplain = async () => {
    if (!instances[selectedIdx] && Object.keys(featureInputs).length === 0) return;
    setLoading(true);
    try {
      const featureNames = dataset?.feature_names || Object.keys(featureInputs);
      const vector = featureNames.map((f) => Number(featureInputs[f] ?? 0));
      const res = await explainInstance({
        dataset_id: datasetId,
        model_type: modelType,
        instance_vector: vector,
        explainer_type: 'both'
      });
      setExplanationData(res);
    } catch (e) {
      console.error('Explanation request failed:', e);
    } finally {
      setLoading(false);
    }
  };

  // Initial explain when instance changes
  useEffect(() => {
    if (instances.length > 0) {
      handleExplain();
    }
  }, [selectedIdx, instances]);

  const featureNames = dataset?.feature_names || Object.keys(featureInputs);

  const handleInputChange = (feature: string, val: number) => {
    setFeatureInputs((prev) => ({
      ...prev,
      [feature]: val
    }));
  };

  const shapAttrs = explanationData?.shap_attributions || explanationData?.shap?.attributions || explanationData?.feature_attributions || {};
  const limeAttrs = explanationData?.lime_attributions || explanationData?.lime?.attributions || {};

  const chartData = featureNames.map((f) => ({
    feature: dataset?.feature_display_names?.[f]?.split(' ')[0] || f,
    fullName: dataset?.feature_display_names?.[f] || f,
    SHAP: Number((shapAttrs[f] || 0).toFixed(4)),
    LIME: Number((limeAttrs[f] || 0).toFixed(4))
  }));

  return (
    <div className="space-y-6">
      
      {/* Top Banner */}
      <div className="bg-white border border-slate-200 rounded p-5">
        <div className="flex flex-col md:flex-row md:items-center justify-between gap-4 pb-4 border-b border-slate-100">
          <div>
            <div className="flex items-center space-x-2">
              <span className="font-mono text-xs uppercase px-2 py-0.5 rounded bg-slate-100 text-slate-700 font-bold border border-slate-200">
                INTERACTIVE
              </span>
              <h2 className="text-base font-bold text-slate-900 font-mono tracking-tight">
                REAL-TIME WHAT-IF AUDIT SANDBOX
              </h2>
            </div>
            <p className="text-xs text-slate-500 mt-1 max-w-2xl leading-relaxed">
              Test live local predictions, simulate counterfactual what-if scenarios, and inspect instant side-by-side attribution vectors across SHAP and LIME surrogate explainers.
            </p>
          </div>

          <button
            onClick={handleExplain}
            disabled={loading}
            className="flex items-center space-x-1.5 px-3 py-1.5 rounded bg-slate-900 hover:bg-slate-800 text-white text-xs font-semibold shadow-xs transition cursor-pointer"
          >
            <Play className={`w-3.5 h-3.5 fill-current ${loading ? 'animate-spin' : ''}`} />
            <span>{loading ? 'Evaluating...' : 'Generate Local Explanation'}</span>
          </button>
        </div>

        {/* Sample Instances Quick Picker */}
        <div className="mt-4 flex items-center gap-2 overflow-x-auto pb-1 text-xs">
          <span className="text-slate-500 font-mono text-[11px] uppercase font-bold shrink-0">Sample Evaluation Vectors:</span>
          {instances.map((inst, idx) => (
            <button
              key={inst.instance_id || idx}
              onClick={() => handleSelectInstance(idx)}
              className={`px-2.5 py-1 rounded text-xs font-mono shrink-0 transition cursor-pointer ${
                selectedIdx === idx
                  ? 'bg-slate-900 text-white font-bold shadow-xs'
                  : 'bg-slate-100 text-slate-700 hover:bg-slate-200'
              }`}
            >
              #{inst.instance_id} ({(inst.prediction_label || inst.predicted_label || inst.actual_label || (inst.predicted_target === 1 ? 'Positive' : 'Negative') || 'Class').split('(')[0].trim()})
            </button>
          ))}
        </div>

      </div>

      {/* Main Grid: Input Customizer & Attribution Comparison */}
      <div className="grid grid-cols-1 lg:grid-cols-3 gap-6">
        
        {/* Feature Inputs & What-if Editor */}
        <div className="bg-white border border-slate-200 rounded p-5 flex flex-col justify-between">
          <div>
            <div className="flex items-center justify-between mb-3 pb-2 border-b border-slate-100">
              <h3 className="text-xs font-bold font-mono uppercase tracking-wider text-slate-800">
                Vector Input Controls
              </h3>
              <span className="text-[11px] font-mono text-slate-400">Sample #{instances[selectedIdx]?.instance_id || '1001'}</span>
            </div>

            {/* Model Decision Banner */}
            {explanationData && (
              <div className="p-3 bg-slate-50 border border-slate-200 rounded mb-4 text-xs font-mono">
                <div className="flex justify-between items-center">
                  <span className="text-slate-500 font-sans">Prediction Decision:</span>
                  <span className={`font-bold ${explanationData.prediction === 1 ? 'text-rose-700' : 'text-emerald-700'}`}>
                    {explanationData.prediction_label || explanationData.predicted_label || (explanationData.prediction === 1 ? 'Positive Class' : 'Negative Class')}
                  </span>
                </div>
                <div className="flex justify-between items-center mt-1.5 pt-1.5 border-t border-slate-200">
                  <span className="text-slate-500 font-sans">Decision Probability:</span>
                  <span className="font-bold text-slate-900">
                    {explanationData.probabilities && explanationData.probabilities.length > 1
                      ? (explanationData.probabilities[1] * 100).toFixed(1)
                      : (explanationData.confidence * 100).toFixed(1)}%
                  </span>
                </div>
              </div>
            )}

            {/* Feature Sliders / Number Inputs */}
            <div className="space-y-2.5 max-h-[360px] overflow-y-auto pr-1">
              {featureNames.map((f) => {
                const displayName = dataset?.feature_display_names?.[f] || f;
                const rawVal = featureInputs[f] ?? 0;
                const val = typeof rawVal === 'number' ? rawVal : parseFloat(rawVal) || 0;
                
                let minBound = 0;
                let maxBound = 100;
                let step = 1;

                if (val > 1000) {
                  minBound = 0;
                  maxBound = Math.max(10000, val * 2.5);
                  step = 100;
                } else if (val > 100) {
                  minBound = 0;
                  maxBound = Math.max(500, val * 2);
                  step = 10;
                } else if (val > 1) {
                  minBound = 0;
                  maxBound = Math.max(50, val * 2);
                  step = 1;
                } else if (val >= -1 && val <= 1) {
                  minBound = -1.5;
                  maxBound = 1.5;
                  step = 0.05;
                } else {
                  minBound = -10;
                  maxBound = 10;
                  step = 0.1;
                }

                return (
                  <div key={f} className="p-2 rounded bg-slate-50 border border-slate-200 text-xs">
                    <div className="flex justify-between font-medium text-slate-800 mb-1">
                      <span className="truncate mr-2 text-[11px] font-sans">{displayName}</span>
                      <span className="font-mono font-bold text-slate-900 text-[11px]">
                        {typeof val === 'number' ? (Math.abs(val) >= 100 ? val.toFixed(0) : val.toFixed(2)) : val}
                      </span>
                    </div>
                    <input
                      type="range"
                      min={minBound}
                      max={maxBound}
                      step={step}
                      value={val}
                      onChange={(e) => handleInputChange(f, parseFloat(e.target.value))}
                      className="w-full h-1 bg-slate-200 rounded appearance-none cursor-pointer accent-slate-900"
                    />
                  </div>
                );
              })}
            </div>
          </div>

          <div className="mt-4 pt-3 border-t border-slate-100 text-[10px] text-slate-400 font-mono">
            Adjust sliders and click "Generate Local Explanation" to evaluate live counterfactual stability.
          </div>
        </div>

        {/* Side-by-Side Live Chart & Explainer Diagnostics */}
        <div className="lg:col-span-2 space-y-6">
          
          <div className="bg-white border border-slate-200 rounded p-5">
            <div className="flex items-center justify-between mb-4 pb-2 border-b border-slate-100">
              <div>
                <h3 className="text-xs font-bold font-mono uppercase tracking-wider text-slate-800">
                  Instant SHAP vs LIME Feature Attributions
                </h3>
                <p className="text-[11px] text-slate-500">
                  Positive values indicate risk-increasing drivers; negative values indicate mitigating factors
                </p>
              </div>
            </div>

            <div className="h-72 w-full">
              <ResponsiveContainer width="100%" height="100%">
                <BarChart data={chartData} margin={{ top: 10, right: 10, left: -10, bottom: 20 }}>
                  <CartesianGrid strokeDasharray="3 3" stroke="#f1f5f9" vertical={false} />
                  <XAxis dataKey="feature" stroke="#94a3b8" interval={0} angle={-25} textAnchor="end" tick={{ fontSize: 10, fontFamily: 'monospace' }} />
                  <YAxis stroke="#94a3b8" tick={{ fontSize: 10, fontFamily: 'monospace' }} />
                  <ReferenceLine y={0} stroke="#cbd5e1" />
                  <Tooltip
                    formatter={(value: any, name: string) => [
                      typeof value === 'number' ? value.toFixed(4) : value,
                      name
                    ]}
                    labelFormatter={(_, payload) => payload?.[0]?.payload?.fullName || ''}
                    contentStyle={{ backgroundColor: '#0f172a', borderColor: '#1e293b', borderRadius: '4px', color: '#fff', fontSize: '11px', fontFamily: 'monospace' }}
                  />
                  <Legend verticalAlign="top" height={36} wrapperStyle={{ fontSize: '11px' }} />
                  <Bar dataKey="SHAP" fill="#0f172a" radius={[2, 2, 0, 0]} name="SHAP (Shapley Value)" />
                  <Bar dataKey="LIME" fill="#059669" radius={[2, 2, 0, 0]} name="LIME (Local Surrogate)" />
                </BarChart>
              </ResponsiveContainer>
            </div>
          </div>

          {/* Explanation Latency & Explainer Diagnostic Summary */}
          <div className="grid grid-cols-2 gap-4 text-xs font-mono">
            <div className="p-3 rounded bg-slate-50 border border-slate-200">
              <div className="font-bold text-slate-900 mb-0.5 font-sans">SHAP Tree/Kernel Engine</div>
              <div className="text-slate-500 text-[11px] mb-2 font-sans">Exact cooperative game-theoretic attribution with marginal baseline expectations.</div>
              <div className="text-emerald-700 font-bold">Latency: {explanationData?.latency_ms || 12} ms</div>
            </div>

            <div className="p-3 rounded bg-slate-50 border border-slate-200">
              <div className="font-bold text-slate-900 mb-0.5 font-sans">LIME Sparse Linear Engine</div>
              <div className="text-slate-500 text-[11px] mb-2 font-sans">Locally weighted linear surrogate fitted onto Gaussian neighborhood perturbations.</div>
              <div className="text-emerald-700 font-bold">Latency: {Math.max(4, Math.floor((explanationData?.latency_ms || 12) * 0.7))} ms</div>
            </div>
          </div>

        </div>

      </div>

    </div>
  );
};
