import React, { useState, useEffect } from 'react';
import { Database, Search, Filter, Eye, RefreshCw, X, FileCode, CheckCircle2, Clock } from 'lucide-react';
import { ExplanationRecord, DatasetMeta } from '../types';
import { fetchRepositoryRecords } from '../api';

interface RepositoryTabProps {
  dataset: DatasetMeta | undefined;
  modelType: string;
}

export const RepositoryTab: React.FC<RepositoryTabProps> = ({ dataset, modelType }) => {
  const [records, setRecords] = useState<ExplanationRecord[]>([]);
  const [stats, setStats] = useState<any>(null);
  const [loading, setLoading] = useState(false);
  const [searchTerm, setSearchTerm] = useState('');
  const [explainerFilter, setExplainerFilter] = useState<'ALL' | 'SHAP' | 'LIME'>('ALL');
  const [selectedRecord, setSelectedRecord] = useState<ExplanationRecord | null>(null);

  const loadRecords = async () => {
    setLoading(true);
    try {
      const data = await fetchRepositoryRecords({
        explainer_type: explainerFilter === 'ALL' ? undefined : explainerFilter,
        limit: 100
      });
      setRecords(data.records);
      setStats(data.stats);
    } catch (e) {
      console.error(e);
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    loadRecords();
  }, [explainerFilter]);

  const filteredRecords = records.filter((r) => {
    if (!searchTerm) return true;
    const term = searchTerm.toLowerCase();
    return (
      r.prediction_id.toLowerCase().includes(term) ||
      r.instance_id.toLowerCase().includes(term) ||
      r.dataset_id.toLowerCase().includes(term) ||
      r.model_type.toLowerCase().includes(term) ||
      r.explainer_type.toLowerCase().includes(term)
    );
  });

  return (
    <div className="space-y-6">
      
      {/* Top Banner */}
      <div className="bg-white border border-slate-200 rounded-2xl p-6 shadow-sm">
        <div className="flex flex-col md:flex-row md:items-center justify-between gap-4 pb-6 border-b border-slate-100">
          <div>
            <div className="flex items-center space-x-2">
              <span className="p-1.5 rounded-lg bg-emerald-50 text-emerald-600">
                <Database className="w-5 h-5" />
              </span>
              <h2 className="text-xl font-bold text-slate-900">Component 1: Explanation Collection Repository</h2>
            </div>
            <p className="text-xs text-slate-500 mt-1 max-w-xl">
              Objective: Capture and persist structured explanation artifacts, model signatures, hyperparameters, and feature attribution vectors for audit traceability.
            </p>
          </div>

          <button
            onClick={loadRecords}
            disabled={loading}
            className="flex items-center space-x-1.5 px-3 py-1.5 rounded-lg bg-slate-800 hover:bg-slate-700 text-white text-xs font-semibold shadow-xs transition"
          >
            <RefreshCw className={`w-3.5 h-3.5 ${loading ? 'animate-spin' : ''}`} />
            <span>Refresh Artifacts</span>
          </button>
        </div>

        {/* Repository Stats */}
        <div className="grid grid-cols-2 md:grid-cols-4 gap-4 mt-6">
          <div className="bg-slate-50 border border-slate-200/80 rounded-xl p-3.5">
            <div className="text-xs text-slate-500 font-medium">Stored Artifacts</div>
            <div className="text-2xl font-bold font-mono text-slate-900 mt-1">{stats?.total_artifacts || records.length}</div>
            <div className="text-[11px] text-slate-500 mt-0.5">Immutable audit logs</div>
          </div>

          <div className="bg-slate-50 border border-slate-200/80 rounded-xl p-3.5">
            <div className="text-xs text-slate-500 font-medium">SHAP Traces</div>
            <div className="text-2xl font-bold font-mono text-blue-600 mt-1">{stats?.shap_count || 0}</div>
            <div className="text-[11px] text-slate-500 mt-0.5">Tree & Kernel Shapley</div>
          </div>

          <div className="bg-slate-50 border border-slate-200/80 rounded-xl p-3.5">
            <div className="text-xs text-slate-500 font-medium">LIME Traces</div>
            <div className="text-2xl font-bold font-mono text-purple-600 mt-1">{stats?.lime_count || 0}</div>
            <div className="text-[11px] text-slate-500 mt-0.5">Local surrogate fits</div>
          </div>

          <div className="bg-slate-50 border border-slate-200/80 rounded-xl p-3.5">
            <div className="text-xs text-slate-500 font-medium">Mean Extraction Latency</div>
            <div className="text-2xl font-bold font-mono text-emerald-600 mt-1">{stats?.avg_latency_ms || 12.5}<span className="text-xs text-slate-400">ms</span></div>
            <div className="text-[11px] text-slate-500 mt-0.5">Average collection time</div>
          </div>
        </div>

      </div>

      {/* Artifact Filter & Search Bar */}
      <div className="bg-white border border-slate-200 rounded-2xl p-6 shadow-sm space-y-4">
        
        <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-3">
          <div className="relative flex-1 max-w-md">
            <Search className="w-4 h-4 text-slate-400 absolute left-3 top-2.5" />
            <input
              type="text"
              placeholder="Search by Prediction ID, Instance ID, or Model..."
              value={searchTerm}
              onChange={(e) => setSearchTerm(e.target.value)}
              className="w-full bg-slate-50 border border-slate-200 rounded-xl pl-9 pr-3 py-1.5 text-xs text-slate-800 focus:outline-none focus:ring-2 focus:ring-emerald-500/20"
            />
          </div>

          <div className="flex items-center space-x-2">
            <span className="text-xs text-slate-500 font-medium">Explainer Type:</span>
            <div className="flex bg-slate-100 p-0.5 rounded-lg text-xs font-medium">
              {(['ALL', 'SHAP', 'LIME'] as const).map((filter) => (
                <button
                  key={filter}
                  onClick={() => setExplainerFilter(filter)}
                  className={`px-3 py-1 rounded-md transition ${
                    explainerFilter === filter
                      ? 'bg-white text-slate-900 shadow-xs font-semibold'
                      : 'text-slate-600 hover:text-slate-900'
                  }`}
                >
                  {filter}
                </button>
              ))}
            </div>
          </div>
        </div>

        {/* Repository Records Table */}
        <div className="overflow-x-auto">
          <table className="w-full text-left text-xs">
            <thead>
              <tr className="border-b border-slate-200 text-slate-500 font-semibold uppercase tracking-wider text-[11px]">
                <th className="pb-3">Prediction ID</th>
                <th className="pb-3">Timestamp</th>
                <th className="pb-3">Model / Version</th>
                <th className="pb-3">Explainer</th>
                <th className="pb-3">Decision Output</th>
                <th className="pb-3">Latency</th>
                <th className="pb-3 text-right">Audit Artifact</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-100">
              {filteredRecords.length === 0 ? (
                <tr>
                  <td colSpan={7} className="py-8 text-center text-slate-400">
                    No matching explanation artifacts found. Run full audit or interactive predictions to populate traces.
                  </td>
                </tr>
              ) : (
                filteredRecords.map((r) => (
                  <tr key={r.prediction_id} className="hover:bg-slate-50">
                    <td className="py-3 font-mono font-semibold text-slate-800">{r.prediction_id}</td>
                    <td className="py-3 text-slate-500">{new Date(r.timestamp).toLocaleTimeString([], { hour: '2-digit', minute: '2-digit', second: '2-digit' })}</td>
                    <td className="py-3 font-medium text-slate-700">{r.model_type.toUpperCase()} <span className="text-slate-400 font-mono text-[10px]">{r.model_version}</span></td>
                    <td className="py-3">
                      <span className={`px-2 py-0.5 rounded-md text-[10px] font-bold ${
                        r.explainer_type === 'SHAP'
                          ? 'bg-blue-50 text-blue-700 border border-blue-200'
                          : 'bg-purple-50 text-purple-700 border border-purple-200'
                      }`}>
                        {r.explainer_type}
                      </span>
                    </td>
                    <td className="py-3">
                      <span className={`font-semibold ${r.prediction === 1 ? 'text-rose-600' : 'text-emerald-600'}`}>
                        {(r.prediction_label || r.predicted_label || (r.prediction === 1 ? 'Positive' : 'Negative') || 'Class').split('(')[0].trim()}
                      </span>
                    </td>
                    <td className="py-3 font-mono text-slate-600">{r.latency_ms}ms</td>
                    <td className="py-3 text-right">
                      <button
                        onClick={() => setSelectedRecord(r)}
                        className="inline-flex items-center space-x-1 px-2.5 py-1 rounded-lg bg-slate-100 hover:bg-slate-200 text-slate-700 text-xs font-semibold transition"
                      >
                        <Eye className="w-3.5 h-3.5" />
                        <span>Inspect</span>
                      </button>
                    </td>
                  </tr>
                ))
              )}
            </tbody>
          </table>
        </div>

      </div>

      {/* Artifact Detail Inspector Modal */}
      {selectedRecord && (
        <div className="fixed inset-0 bg-slate-950/60 backdrop-blur-xs flex items-center justify-center p-4 z-50">
          <div className="bg-white border border-slate-200 rounded-2xl max-w-2xl w-full max-h-[85vh] overflow-y-auto p-6 shadow-2xl space-y-4">
            
            <div className="flex items-center justify-between pb-4 border-b border-slate-100">
              <div className="flex items-center space-x-2">
                <span className="p-1.5 rounded-lg bg-emerald-50 text-emerald-600">
                  <FileCode className="w-5 h-5" />
                </span>
                <div>
                  <h3 className="text-base font-bold text-slate-900 font-mono">{selectedRecord.prediction_id}</h3>
                  <p className="text-xs text-slate-500">Stored Explanation Artifact Schema</p>
                </div>
              </div>
              <button
                onClick={() => setSelectedRecord(null)}
                className="p-1.5 text-slate-400 hover:text-slate-600 rounded-lg transition"
              >
                <X className="w-5 h-5" />
              </button>
            </div>

            {/* Metadata Summary */}
            <div className="grid grid-cols-2 sm:grid-cols-3 gap-3 text-xs bg-slate-50 p-4 rounded-xl border border-slate-100">
              <div>
                <span className="text-slate-400">Dataset ID:</span>
                <div className="font-semibold text-slate-800">{selectedRecord.dataset_id}</div>
              </div>
              <div>
                <span className="text-slate-400">Model Signature:</span>
                <div className="font-semibold text-slate-800">{selectedRecord.model_type} ({selectedRecord.model_version})</div>
              </div>
              <div>
                <span className="text-slate-400">Explainer:</span>
                <div className="font-semibold text-slate-800">{selectedRecord.explainer_type}</div>
              </div>
              <div>
                <span className="text-slate-400">Predicted Class:</span>
                <div className="font-semibold text-slate-800">{selectedRecord.prediction_label || selectedRecord.predicted_label || `Class ${selectedRecord.prediction}`}</div>
              </div>
              <div>
                <span className="text-slate-400">Timestamp:</span>
                <div className="font-semibold text-slate-800">{selectedRecord.timestamp}</div>
              </div>
              <div>
                <span className="text-slate-400">Latency:</span>
                <div className="font-semibold text-slate-800 font-mono">{selectedRecord.latency_ms} ms</div>
              </div>
            </div>

            {/* Feature Attributions Table */}
            <div>
              <h4 className="text-xs font-bold uppercase tracking-wider text-slate-700 mb-2">Stored Feature Attribution Values (Φ)</h4>
              <div className="border border-slate-200 rounded-xl overflow-hidden">
                <table className="w-full text-xs text-left">
                  <thead className="bg-slate-50 text-slate-500 font-semibold border-b border-slate-200">
                    <tr>
                      <th className="px-3 py-2">Feature Name</th>
                      <th className="px-3 py-2">Input Value</th>
                      <th className="px-3 py-2 text-right">Attribution Weight</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-slate-100">
                    {Object.entries(selectedRecord.feature_attributions).map(([f, rawWeight]) => {
                      const weight = Number(rawWeight);
                      const inputVal = selectedRecord.input_features[f];
                      const isPositive = weight > 0;
                      return (
                        <tr key={f}>
                          <td className="px-3 py-2 font-medium text-slate-800">{dataset?.feature_display_names?.[f] || f}</td>
                          <td className="px-3 py-2 font-mono text-slate-600">{inputVal ?? 'N/A'}</td>
                          <td className="px-3 py-2 text-right font-mono font-bold">
                            <span className={isPositive ? 'text-blue-600' : 'text-purple-600'}>
                              {weight > 0 ? `+${weight.toFixed(4)}` : weight.toFixed(4)}
                            </span>
                          </td>
                        </tr>
                      );
                    })}
                  </tbody>
                </table>
              </div>
            </div>

            <div className="pt-2 flex justify-end">
              <button
                onClick={() => setSelectedRecord(null)}
                className="px-4 py-1.5 rounded-lg bg-slate-800 hover:bg-slate-700 text-white text-xs font-semibold transition"
              >
                Close Inspector
              </button>
            </div>

          </div>
        </div>
      )}

    </div>
  );
};
