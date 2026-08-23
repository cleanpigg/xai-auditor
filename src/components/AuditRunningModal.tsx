import React, { useEffect, useState } from 'react';
import { RefreshCw, ShieldCheck, Zap, BarChart3, GitCompare, Sliders, Activity, Clock, CheckCircle2 } from 'lucide-react';

interface AuditRunningModalProps {
  isOpen: boolean;
}

export const AuditRunningModal: React.FC<AuditRunningModalProps> = ({ isOpen }) => {
  const [activeStep, setActiveStep] = useState(0);

  const steps = [
    { label: 'Component 1: Ingesting Model & Feature Background Distribution', icon: RefreshCw },
    { label: 'Component 2: Stability Auditor — ε-Perturbation & Lipschitz bounds', icon: Zap },
    { label: 'Component 3: Fidelity Auditor — ROAR Feature Removal & KAR Insertion', icon: BarChart3 },
    { label: 'Component 4: Consistency Auditor — SHAP vs LIME Concordance', icon: GitCompare },
    { label: 'Component 5: Manipulation Auditor — Seed & Background Sensitivity', icon: Sliders },
    { label: 'Component 6: Drift Auditor — Population Stability Index (PSI)', icon: Activity },
    { label: 'Component 7: Coverage Auditor — Latency Profile & SLA Verification', icon: Clock },
    { label: 'Risk Engine: Aggregating Weighted Scores & Generating Governance Report', icon: ShieldCheck }
  ];

  useEffect(() => {
    if (!isOpen) {
      setActiveStep(0);
      return;
    }

    const interval = setInterval(() => {
      setActiveStep((prev) => (prev < steps.length - 1 ? prev + 1 : prev));
    }, 650);

    return () => clearInterval(interval);
  }, [isOpen]);

  if (!isOpen) return null;

  return (
    <div className="fixed inset-0 bg-slate-950/70 backdrop-blur-xs flex items-center justify-center p-4 z-50">
      <div className="bg-slate-900 border border-slate-800 text-white rounded-2xl max-w-lg w-full p-6 shadow-2xl space-y-6">
        
        <div className="flex items-center space-x-3 pb-4 border-b border-slate-800">
          <div className="p-2.5 rounded-xl bg-emerald-500/20 text-emerald-400 border border-emerald-500/30">
            <RefreshCw className="w-6 h-6 animate-spin" />
          </div>
          <div>
            <h3 className="text-base font-bold text-white">Running Full Explanation Audit</h3>
            <p className="text-xs text-slate-400">Executing independent 6-dimension assurance pipeline in Flask backend...</p>
          </div>
        </div>

        {/* Step Progress List */}
        <div className="space-y-3">
          {steps.map((step, idx) => {
            const Icon = step.icon;
            const isDone = idx < activeStep;
            const isCurrent = idx === activeStep;

            return (
              <div
                key={idx}
                className={`flex items-center space-x-3 p-2.5 rounded-xl text-xs transition ${
                  isCurrent
                    ? 'bg-slate-800 border border-emerald-500/40 text-emerald-300 font-semibold'
                    : isDone
                    ? 'text-slate-400 bg-slate-800/40'
                    : 'text-slate-600'
                }`}
              >
                <div className="shrink-0">
                  {isDone ? (
                    <CheckCircle2 className="w-4 h-4 text-emerald-400" />
                  ) : isCurrent ? (
                    <Icon className="w-4 h-4 text-emerald-400 animate-spin" />
                  ) : (
                    <div className="w-4 h-4 rounded-full border border-slate-700 flex items-center justify-center text-[10px]">
                      {idx + 1}
                    </div>
                  )}
                </div>
                <span className="truncate">{step.label}</span>
              </div>
            );
          })}
        </div>

        <div className="text-center text-[11px] text-slate-500">
          Processing real Shapley values and local linear surrogates on Python backend.
        </div>

      </div>
    </div>
  );
};
