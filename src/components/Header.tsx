import React from 'react';
import { 
  Play, 
  Database, 
  Cpu, 
  RefreshCw, 
  PlusCircle, 
  Menu, 
  HelpCircle, 
  Settings, 
  ShieldCheck 
} from 'lucide-react';
import { DatasetMeta, ModelMeta, ModelInfo } from '../types';
import { NavSection } from './Sidebar';

interface HeaderProps {
  activeSection: NavSection;
  datasets: DatasetMeta[];
  selectedDatasetId: string;
  onSelectDataset: (id: string) => void;
  models: ModelMeta[];
  selectedModelType: string;
  onSelectModel: (type: string) => void;
  modelInfo: ModelInfo | null;
  isRunningAudit: boolean;
  onRunAudit: () => void;
  backendHealthy: boolean;
  onOpenUploadModal: () => void;
  onOpenSettings: () => void;
  onOpenHelp: () => void;
  onToggleMobileMenu: () => void;
}

const sectionTitles: Record<NavSection, { title: string; subtitle: string }> = {
  overview: {
    title: 'Audit Overview & Executive Status',
    subtitle: 'High-level synthesis of explanation trustworthiness and risk findings'
  },
  dataset: {
    title: 'Dataset & Ingestion Verification',
    subtitle: 'Schema validation, class distribution, data health and sample records'
  },
  analysis: {
    title: 'Model & Explanation Audit Engine',
    subtitle: 'Dual-surrogate (SHAP / LIME) perturbation and empirical testing cockpit'
  },
  results: {
    title: 'Audit Results & Risk Scorecard',
    subtitle: 'Quantitative evaluation across the 6 core explanation dimensions'
  },
  evidence: {
    title: 'Evidence & Verification Deep-Dive',
    subtitle: 'Empirical measurement curves, ablation benchmarks and stability metrics'
  },
  interactive: {
    title: 'Interactive What-If Sandbox',
    subtitle: 'Real-time feature perturbation and counterfactual attribution comparison'
  },
  reports: {
    title: 'Regulatory Governance Dossier',
    subtitle: 'Formal Model Risk Management audit certificate (SR 11-7 & EU AI Act)'
  },
  repository: {
    title: 'Explanation Collection Repository',
    subtitle: 'Audit trace logs, reproducible hyperparameters and attribution artifacts'
  }
};

export const Header: React.FC<HeaderProps> = ({
  activeSection,
  datasets,
  selectedDatasetId,
  onSelectDataset,
  models,
  selectedModelType,
  onSelectModel,
  modelInfo,
  isRunningAudit,
  onRunAudit,
  backendHealthy,
  onOpenUploadModal,
  onOpenSettings,
  onOpenHelp,
  onToggleMobileMenu
}) => {
  const currentSection = sectionTitles[activeSection] || sectionTitles.overview;

  return (
    <header className="bg-white border-b border-slate-200 sticky top-0 z-30 shadow-xs">
      <div className="px-4 sm:px-6 py-2.5 flex items-center justify-between gap-4">
        
        {/* Left: Mobile Toggle & Context Breadcrumb */}
        <div className="flex items-center space-x-3 min-w-0">
          <button
            onClick={onToggleMobileMenu}
            className="lg:hidden p-1.5 rounded-lg text-slate-600 hover:text-slate-900 hover:bg-slate-100 transition cursor-pointer"
            aria-label="Toggle navigation"
          >
            <Menu className="w-5 h-5" />
          </button>

          <div className="min-w-0">
            <h2 className="text-sm font-bold text-slate-900 tracking-tight truncate">
              {currentSection.title}
            </h2>
            <p className="text-[11px] text-slate-500 hidden sm:block truncate">
              {currentSection.subtitle}
            </p>
          </div>
        </div>

        {/* Right: Operational Controls & Context Pickers */}
        <div className="flex items-center space-x-2 shrink-0">
          
          {/* Compact Dataset Selector */}
          <div className="hidden sm:flex items-center bg-slate-50 border border-slate-200 rounded-lg px-2.5 py-1 text-xs text-slate-700">
            <Database className="w-3.5 h-3.5 mr-1.5 text-slate-500 shrink-0" />
            <select
              id="header-dataset-select"
              value={selectedDatasetId}
              onChange={(e) => onSelectDataset(e.target.value)}
              className="bg-transparent border-none text-xs font-medium text-slate-800 focus:outline-none cursor-pointer pr-1"
            >
              {datasets.map((d) => (
                <option key={d.id} value={d.id}>
                  {d.name} ({(d.domain || 'Domain').split('&')[0].trim()})
                </option>
              ))}
            </select>
          </div>

          {/* Upload Custom Dataset CTA */}
          <button
            onClick={onOpenUploadModal}
            title="Upload CSV dataset to audit"
            className="hidden md:flex items-center space-x-1.5 px-2.5 py-1 rounded-lg text-xs font-semibold bg-slate-100 hover:bg-slate-200 text-slate-700 border border-slate-200 transition cursor-pointer"
          >
            <PlusCircle className="w-3.5 h-3.5 text-slate-600" />
            <span>Upload Dataset</span>
          </button>

          {/* Compact Model Selector */}
          <div className="hidden sm:flex items-center bg-slate-50 border border-slate-200 rounded-lg px-2.5 py-1 text-xs text-slate-700">
            <Cpu className="w-3.5 h-3.5 mr-1.5 text-slate-500 shrink-0" />
            <select
              id="header-model-select"
              value={selectedModelType}
              onChange={(e) => onSelectModel(e.target.value)}
              className="bg-transparent border-none text-xs font-medium text-slate-800 focus:outline-none cursor-pointer pr-1"
            >
              {models.map((m) => (
                <option key={m.id} value={m.id}>
                  {m.name}
                </option>
              ))}
            </select>
          </div>

          {/* Backend Status Dot */}
          <div 
            className="hidden xl:flex items-center px-2 py-1 rounded-lg bg-slate-50 border border-slate-200 text-[11px] text-slate-600"
            title={backendHealthy ? "Dual-surrogate engine online (SHAP & LIME)" : "Connecting to backend..."}
          >
            <div className={`w-2 h-2 rounded-full mr-1.5 ${backendHealthy ? 'bg-emerald-500' : 'bg-amber-400'}`} />
            <span>{backendHealthy ? 'API Online' : 'Connecting...'}</span>
          </div>

          {/* Quick Primary Action: Run Full Audit */}
          <button
            id="header-run-audit-btn"
            onClick={onRunAudit}
            disabled={isRunningAudit || !backendHealthy}
            className={`flex items-center space-x-1.5 px-3.5 py-1.5 rounded-lg text-xs font-semibold transition cursor-pointer ${
              isRunningAudit
                ? 'bg-slate-200 text-slate-500 cursor-not-allowed'
                : 'bg-slate-900 hover:bg-slate-800 text-white shadow-xs active:scale-98'
            }`}
          >
            {isRunningAudit ? (
              <>
                <RefreshCw className="w-3.5 h-3.5 animate-spin text-emerald-400" />
                <span>Auditing...</span>
              </>
            ) : (
              <>
                <Play className="w-3 h-3 fill-current text-emerald-400" />
                <span>Run Full Audit</span>
              </>
            )}
          </button>

          {/* Quick Help & Settings icons */}
          <button
            onClick={onOpenHelp}
            title="Assurance Methodology Reference"
            className="p-1.5 rounded-lg text-slate-500 hover:text-slate-800 hover:bg-slate-100 transition cursor-pointer"
          >
            <HelpCircle className="w-4 h-4" />
          </button>
          <button
            onClick={onOpenSettings}
            title="Audit Settings & Thresholds"
            className="p-1.5 rounded-lg text-slate-500 hover:text-slate-800 hover:bg-slate-100 transition cursor-pointer"
          >
            <Settings className="w-4 h-4" />
          </button>

        </div>

      </div>
    </header>
  );
};
