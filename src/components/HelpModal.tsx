import React from 'react';
import { X, HelpCircle, BookOpen, ShieldCheck, Zap, BarChart3, GitCompare, Sliders, Activity, Clock } from 'lucide-react';

interface HelpModalProps {
  isOpen: boolean;
  onClose: () => void;
}

export const HelpModal: React.FC<HelpModalProps> = ({ isOpen, onClose }) => {
  if (!isOpen) return null;

  const dimensions = [
    {
      name: '1. Stability',
      icon: Zap,
      desc: 'Measures sensitivity to input noise via local Lipschitz continuity envelopes. Evaluates if minor noise flips explanatory rankings.'
    },
    {
      name: '2. Fidelity',
      icon: BarChart3,
      desc: 'Assesses whether feature removals (ROAR) and insertions (KAR) actually degrade/recover model confidence in alignment with attributions.'
    },
    {
      name: '3. Consistency',
      icon: GitCompare,
      desc: 'Cross-evaluates concordance between independent explanation methods (e.g. cooperative game-theoretic SHAP vs local linear surrogate LIME).'
    },
    {
      name: '4. Manipulation Resistance',
      icon: Sliders,
      desc: 'Quantifies susceptibility to adversarial parameter cherry-picking, background sample variations, and random seed instability.'
    },
    {
      name: '5. Explanation Drift',
      icon: Activity,
      desc: 'Applies Population Stability Index (PSI) and Wasserstein distance to detect temporal shifts in feature importance distributions over time.'
    },
    {
      name: '6. Generation Coverage',
      icon: Clock,
      desc: 'Verifies explanation API availability, timeout resistance, and latency percentiles (p50/p95/p99) against operational SLA budgets.'
    }
  ];

  return (
    <div className="fixed inset-0 bg-slate-950/60 backdrop-blur-xs flex items-center justify-center p-4 z-50">
      <div className="bg-white border border-slate-200 rounded-2xl max-w-xl w-full max-h-[85vh] overflow-y-auto p-6 shadow-2xl space-y-4">
        
        <div className="flex items-center justify-between pb-3 border-b border-slate-100">
          <div className="flex items-center space-x-2">
            <span className="p-1.5 rounded-lg bg-slate-100 text-slate-700">
              <BookOpen className="w-4 h-4" />
            </span>
            <div>
              <h3 className="text-sm font-bold text-slate-900">Explainability Assurance Methodology</h3>
              <p className="text-[11px] text-slate-500">Core concepts from the Explainability Auditor Architecture Proposal</p>
            </div>
          </div>
          <button
            onClick={onClose}
            className="p-1 text-slate-400 hover:text-slate-600 rounded-lg transition"
          >
            <X className="w-4 h-4" />
          </button>
        </div>

        {/* Shift from generation to assurance */}
        <div className="p-3 bg-slate-50 border border-slate-200 rounded-lg text-xs space-y-1">
          <div className="font-bold text-slate-800">The Assurance Paradigm Shift</div>
          <p className="text-slate-600 text-[11px] leading-relaxed">
            Existing XAI tools focus on <em>generating</em> explanations. The Explainability Auditor acts as an independent supervisory layer that answers: <strong>"How trustworthy is the explanation being used to justify this decision?"</strong>
          </p>
        </div>

        {/* 6 Dimensions Overview */}
        <div className="space-y-2.5">
          <h4 className="text-xs font-bold font-mono uppercase tracking-wider text-slate-700">
            The 6 Core Audit Dimensions
          </h4>
          <div className="grid grid-cols-1 gap-2 text-xs">
            {dimensions.map((d, i) => {
              const Icon = d.icon;
              return (
                <div key={i} className="p-2.5 bg-slate-50 rounded-lg border border-slate-200 flex items-start space-x-2.5">
                  <Icon className="w-4 h-4 text-slate-600 shrink-0 mt-0.5" />
                  <div>
                    <div className="font-semibold text-slate-900">{d.name}</div>
                    <p className="text-[11px] text-slate-500 mt-0.5 leading-relaxed">{d.desc}</p>
                  </div>
                </div>
              );
            })}
          </div>
        </div>

        <div className="pt-3 border-t border-slate-100 flex justify-end">
          <button
            onClick={onClose}
            className="px-4 py-1.5 rounded-lg bg-slate-900 hover:bg-slate-800 text-white text-xs font-semibold shadow-xs transition"
          >
            Close Guide
          </button>
        </div>

      </div>
    </div>
  );
};
