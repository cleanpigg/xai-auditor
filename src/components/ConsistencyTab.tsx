import React, { useState } from 'react';
import { GitCompare, RefreshCw, CheckCircle2, AlertTriangle, ArrowRight, Layers, HelpCircle } from 'lucide-react';
import { ResponsiveContainer, BarChart, Bar, XAxis, YAxis, Tooltip, Legend, CartesianGrid } from 'recharts';
import { ConsistencyResult, DatasetMeta } from '../types';
import { runConsistencyAudit } from '../api';

interface ConsistencyTabProps {
  initialResult: ConsistencyResult | null;
  datasetId: string;
  modelType: string;
  dataset: DatasetMeta | undefined;
}

export const ConsistencyTab: React.FC<ConsistencyTabProps> = ({
  initialResult,
  datasetId,
  modelType,
  dataset
}) => {
  const [result, setResult] = useState<ConsistencyResult | null>(initialResult);
  const [loading, setLoading] = useState(false);
  const [topK, setTopK] = useState(3);
  const [selectedInstanceIndex, setSelectedInstanceIndex] = useState(0);

  const handleRerun = async () => {
    setLoading(true);
    try {
      const res = await runConsistencyAudit(datasetId, modelType, topK, 12);
      setResult(res);
    } catch (e) {
      console.error(e);
    } finally {
      setLoading(false);
    }
  };

  const score = result?.score ?? 65.0;
  const metrics = result?.metrics ?? {
    top_k_feature_overlap: 0.65,
    rank_correlation: 0.62,
    sign_agreement: 0.82,
    attribution_similarity: 0.71,
    consistency_score: 65.0
  };

  const featureAgreement = result?.feature_agreement_analysis ?? [];
  const comparisons = result?.instance_comparisons ?? [];
  const currentComparison = comparisons[selectedInstanceIndex] || null;

  const chartData = currentComparison
    ? Object.keys(currentComparison.shap_attributions).map((feat) => ({
        feature: dataset?.feature_display_names?.[feat]?.split(' ')[0] || feat,
        fullName: dataset?.feature_display_names?.[feat] || feat,
        SHAP: Number((currentComparison.shap_attributions[feat] || 0).toFixed(4)),
        LIME: Number((currentComparison.lime_attributions[feat] || 0).toFixed(4))
      }))
    : [];

  return (
    <div className="space-y-6">
      
      {/* Header & Score Banner */}
      <div className="bg-white border border-slate-200 rounded p-5">
        <div className="flex flex-col md:flex-row md:items-center justify-between gap-4 pb-4 border-b border-slate-100">
          <div>
            <div className="flex items-center space-x-2">
              <span className="font-mono text-xs uppercase px-2 py-0.5 rounded bg-slate-100 text-slate-700 font-bold border border-slate-200">
                DIMENSION 03
              </span>
              <h2 className="text-base font-bold text-slate-900 font-mono tracking-tight">
                CROSS-METHOD CONSISTENCY AUDIT
              </h2>
            </div>
            <p className="text-xs text-slate-500 mt-1 max-w-2xl leading-relaxed">
              Assesses concordance between distinct post-hoc explanation families (SHAP Game-Theoretic Shapley values vs LIME Sparse Local Linear Surrogates) to flag contradictory stakeholder rationales.
            </p>
          </div>

          <div className="flex items-center gap-3">
            <div className="flex items-center space-x-2 bg-slate-50 border border-slate-200 rounded px-2.5 py-1 text-xs text-slate-700">
              <span className="font-medium text-slate-600">Top-k Drivers:</span>
              <select
                value={topK}
                onChange={(e) => setTopK(parseInt(e.target.value))}
                className="bg-transparent font-semibold text-slate-900 focus:outline-none cursor-pointer font-mono"
              >
                <option value={2}>Top 2 Features</option>
                <option value={3}>Top 3 Features</option>
                <option value={5}>Top 5 Features</option>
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
            <div className="text-[11px] font-mono text-slate-500 uppercase">Consistency Index (Weight 20%)</div>
            <div className="text-2xl font-bold font-mono text-slate-900 mt-1">
              {score.toFixed(1)}
              <span className="text-xs text-slate-400 font-normal"> / 100</span>
            </div>
            <div className="text-[11px] font-medium mt-1">
              {score >= 80 ? (
                <span className="text-emerald-700 font-medium">✓ High Method Concordance</span>
              ) : score >= 60 ? (
                <span className="text-amber-700 font-medium">⚠ Moderate Divergence</span>
              ) : (
                <span className="text-rose-700 font-medium">✗ Conflicting Narratives</span>
              )}
            </div>
          </div>

          <div className="bg-slate-50 border border-slate-200 rounded p-4">
            <div className="text-[11px] font-mono text-slate-500 uppercase">Top-{topK} Overlap (Jaccard)</div>
            <div className="text-2xl font-bold font-mono text-slate-900 mt-1">
              {(metrics.top_k_feature_overlap * 100).toFixed(1)}%
            </div>
            <div className="text-[11px] text-slate-500 mt-1 font-mono">
              Key Driver Intersection (Target &gt; 70%)
            </div>
          </div>

          <div className="bg-slate-50 border border-slate-200 rounded p-4">
            <div className="text-[11px] font-mono text-slate-500 uppercase">Sign Agreement Rate</div>
            <div className="text-2xl font-bold font-mono text-slate-900 mt-1">
              {(metrics.sign_agreement * 100).toFixed(1)}%
            </div>
            <div className="text-[11px] text-slate-500 mt-1 font-mono">
              Positive vs Negative Attribution Polarity
            </div>
          </div>

          <div className="bg-slate-50 border border-slate-200 rounded p-4">
            <div className="text-[11px] font-mono text-slate-500 uppercase">Vector Cosine Similarity</div>
            <div className="text-2xl font-bold font-mono text-slate-900 mt-1">
              {metrics.attribution_similarity.toFixed(3)}
            </div>
            <div className="text-[11px] text-slate-500 mt-1 font-mono">
              Vector Space Alignment (Target &gt; 0.75)
            </div>
          </div>

        </div>

        {/* Qualitative Finding */}
        <div className="mt-4 p-3 bg-slate-50 border border-slate-200 rounded text-xs text-slate-700 flex items-start space-x-2.5">
          <AlertTriangle className="w-4 h-4 text-amber-600 shrink-0 mt-0.5" />
          <div>
            <strong className="text-slate-900 font-medium">Auditor Finding: </strong>
            {result?.finding || "Moderate cross-method alignment: SHAP and LIME agree on primary decision factors but diverge on tertiary feature importance order."}
          </div>
        </div>

      </div>

      {/* Instance Comparison & Consensus Matrix */}
      <div className="grid grid-cols-1 lg:grid-cols-3 gap-6">
        
        {/* SHAP vs LIME Attribution Vector Chart */}
        <div className="lg:col-span-2 bg-white border border-slate-200 rounded p-5">
          <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-2 mb-4 pb-2 border-b border-slate-100">
            <div>
              <h3 className="text-xs font-bold font-mono uppercase tracking-wider text-slate-800">
                SHAP vs LIME Side-by-Side Attribution Vector
              </h3>
              <p className="text-[11px] text-slate-500">
                Instance #{currentComparison?.instance_id || 1001} • Jaccard: {((currentComparison?.top_k_jaccard || 0.65) * 100).toFixed(0)}% • Cosine: {currentComparison?.cosine_similarity || 0.71}
              </p>
            </div>

            {comparisons.length > 1 && (
              <div className="flex space-x-1 font-mono">
                {comparisons.map((_, idx) => (
                  <button
                    key={idx}
                    onClick={() => setSelectedInstanceIndex(idx)}
                    className={`px-2 py-0.5 rounded text-xs font-semibold ${
                      selectedInstanceIndex === idx ? 'bg-slate-900 text-white' : 'bg-slate-100 text-slate-600 hover:bg-slate-200'
                    }`}
                  >
                    Case {idx + 1}
                  </button>
                ))}
              </div>
            )}
          </div>

          <div className="h-72 w-full">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={chartData} margin={{ top: 10, right: 10, left: -10, bottom: 20 }}>
                <CartesianGrid strokeDasharray="3 3" stroke="#f1f5f9" vertical={false} />
                <XAxis dataKey="feature" stroke="#94a3b8" interval={0} angle={-25} textAnchor="end" tick={{ fontSize: 10, fontFamily: 'monospace' }} />
                <YAxis stroke="#94a3b8" tick={{ fontSize: 10, fontFamily: 'monospace' }} />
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
                <Bar dataKey="LIME" fill="#059669" radius={[2, 2, 0, 0]} name="LIME (Ridge Surrogate)" />
              </BarChart>
            </ResponsiveContainer>
          </div>
        </div>

        {/* Feature Agreement Matrix */}
        <div className="bg-white border border-slate-200 rounded p-5 flex flex-col justify-between">
          <div>
            <h3 className="text-xs font-bold font-mono uppercase tracking-wider text-slate-800 mb-1">
              Method Concordance Matrix
            </h3>
            <p className="text-[11px] text-slate-500 mb-3 pb-2 border-b border-slate-100">
              Cross-instance agreement rate across all test samples
            </p>

            <div className="space-y-2 max-h-64 overflow-y-auto pr-1">
              {featureAgreement.map((item) => {
                const displayName = dataset?.feature_display_names?.[item.feature] || item.feature;
                return (
                  <div key={item.feature} className="p-2 rounded bg-slate-50 border border-slate-200 flex items-center justify-between text-xs">
                    <div className="truncate mr-2">
                      <div className="font-semibold text-slate-800 truncate text-[11px] font-sans">{displayName}</div>
                      <div className="text-[10px] font-mono text-slate-400">Directional Alignment</div>
                    </div>
                    <div className="flex items-center space-x-2 shrink-0 font-mono">
                      <span className="font-bold text-slate-700 text-xs">{item.agreement_rate}%</span>
                      <span className={`text-[9px] px-1.5 py-0.5 rounded font-semibold uppercase ${
                        item.status === 'Consensus'
                          ? 'bg-emerald-50 text-emerald-700 border border-emerald-200'
                          : item.status === 'Moderate Divergence'
                          ? 'bg-amber-50 text-amber-700 border border-amber-200'
                          : 'bg-rose-50 text-rose-700 border border-rose-200'
                      }`}>
                        {item.status === 'Consensus' ? 'Agreed' : 'Divergent'}
                      </span>
                    </div>
                  </div>
                );
              })}
            </div>
          </div>

          <div className="pt-3 border-t border-slate-100 text-[10px] text-slate-400 font-mono">
            Metric: Jaccard Similarity Coefficient & Sign Alignment
          </div>
        </div>

      </div>

    </div>
  );
};
