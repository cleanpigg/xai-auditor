import React, { useState } from 'react';
import { X, Settings, ShieldCheck, Sliders, Save, Check } from 'lucide-react';

interface SettingsModalProps {
  isOpen: boolean;
  onClose: () => void;
}

export const SettingsModal: React.FC<SettingsModalProps> = ({ isOpen, onClose }) => {
  const [leadAuditor, setLeadAuditor] = useState('Senior Model Risk Assurance Officer');
  const [framework, setFramework] = useState('Fed SR 11-7 / EU AI Act Article 13');
  const [epsilonThreshold, setEpsilonThreshold] = useState('0.02');
  const [psiThreshold, setPsiThreshold] = useState('0.10');
  const [savedNotice, setSavedNotice] = useState(false);

  if (!isOpen) return null;

  const handleSave = () => {
    setSavedNotice(true);
    setTimeout(() => {
      setSavedNotice(false);
      onClose();
    }, 800);
  };

  return (
    <div className="fixed inset-0 bg-slate-950/60 backdrop-blur-xs flex items-center justify-center p-4 z-50">
      <div className="bg-white border border-slate-200 rounded-2xl max-w-lg w-full p-6 shadow-2xl space-y-4">
        
        <div className="flex items-center justify-between pb-3 border-b border-slate-100">
          <div className="flex items-center space-x-2">
            <span className="p-1.5 rounded-lg bg-slate-100 text-slate-700">
              <Settings className="w-4 h-4" />
            </span>
            <div>
              <h3 className="text-sm font-bold text-slate-900">Audit Thresholds & Governance Config</h3>
              <p className="text-[11px] text-slate-500">Configure supervisory bounds, tolerance levels and sign-off standards</p>
            </div>
          </div>
          <button
            onClick={onClose}
            className="p-1 text-slate-400 hover:text-slate-600 rounded-lg transition"
          >
            <X className="w-4 h-4" />
          </button>
        </div>

        <div className="space-y-3.5 text-xs">
          
          <div>
            <label className="block text-slate-700 font-semibold mb-1">Lead Assurance Officer / Team</label>
            <input
              type="text"
              value={leadAuditor}
              onChange={(e) => setLeadAuditor(e.target.value)}
              className="w-full bg-slate-50 border border-slate-200 rounded-lg px-3 py-1.5 text-slate-800 focus:outline-none focus:ring-1 focus:ring-slate-900"
            />
          </div>

          <div>
            <label className="block text-slate-700 font-semibold mb-1">Regulatory Governance Standard</label>
            <select
              value={framework}
              onChange={(e) => setFramework(e.target.value)}
              className="w-full bg-slate-50 border border-slate-200 rounded-lg px-3 py-1.5 text-slate-800 focus:outline-none focus:ring-1 focus:ring-slate-900 cursor-pointer"
            >
              <option value="Fed SR 11-7 / EU AI Act Article 13">Fed SR 11-7 / EU AI Act Article 13 (High Risk Banking/Credit)</option>
              <option value="NIST AI RMF 1.0">NIST AI RMF 1.0 (US Federal Agency Standard)</option>
              <option value="EBA Guidelines on ICT and Security">EBA Guidelines on Internal Rating Models</option>
            </select>
          </div>

          <div className="grid grid-cols-2 gap-3 pt-1">
            <div>
              <label className="block text-slate-700 font-semibold mb-1">Stability Tolerance (ε)</label>
              <input
                type="text"
                value={epsilonThreshold}
                onChange={(e) => setEpsilonThreshold(e.target.value)}
                className="w-full bg-slate-50 border border-slate-200 rounded-lg px-3 py-1.5 font-mono text-slate-800 focus:outline-none"
              />
              <span className="text-[10px] text-slate-400 mt-0.5 block">Max ±2% local variation</span>
            </div>

            <div>
              <label className="block text-slate-700 font-semibold mb-1">PSI Drift Alarm Threshold</label>
              <input
                type="text"
                value={psiThreshold}
                onChange={(e) => setPsiThreshold(e.target.value)}
                className="w-full bg-slate-50 border border-slate-200 rounded-lg px-3 py-1.5 font-mono text-slate-800 focus:outline-none"
              />
              <span className="text-[10px] text-slate-400 mt-0.5 block">Alert if PSI &gt; 0.10</span>
            </div>
          </div>

          <div className="p-3 bg-slate-50 rounded-lg border border-slate-200 text-[11px] text-slate-600">
            <span className="font-semibold text-slate-800">Weights Configuration: </span>
            Stability (25%) • Fidelity (25%) • Consistency (15%) • Manipulation (20%) • Drift (10%) • Coverage (5%).
          </div>

        </div>

        <div className="pt-3 border-t border-slate-100 flex items-center justify-between">
          <span className="text-[11px] text-slate-500 font-mono">
            {savedNotice ? '✓ Settings applied' : 'Applies to active audit session'}
          </span>
          <div className="flex items-center space-x-2">
            <button
              onClick={onClose}
              className="px-3 py-1.5 rounded-lg text-slate-600 hover:bg-slate-100 text-xs font-semibold"
            >
              Cancel
            </button>
            <button
              onClick={handleSave}
              className="flex items-center space-x-1 px-4 py-1.5 rounded-lg bg-slate-900 hover:bg-slate-800 text-white text-xs font-semibold shadow-xs transition"
            >
              <Save className="w-3.5 h-3.5" />
              <span>Save Changes</span>
            </button>
          </div>
        </div>

      </div>
    </div>
  );
};
