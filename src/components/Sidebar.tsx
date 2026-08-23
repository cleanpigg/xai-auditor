import React from 'react';
import { 
  ShieldCheck, 
  LayoutDashboard, 
  Database, 
  Cpu, 
  Award, 
  Microscope, 
  SlidersHorizontal, 
  FileText, 
  Archive, 
  Settings, 
  HelpCircle,
  CheckCircle2,
  AlertTriangle,
  ChevronRight
} from 'lucide-react';
import { DatasetMeta, GovernanceReport, RiskSummary } from '../types';

export type NavSection = 
  | 'overview' 
  | 'dataset' 
  | 'analysis' 
  | 'results' 
  | 'evidence' 
  | 'interactive' 
  | 'reports' 
  | 'repository';

interface SidebarProps {
  activeSection: NavSection;
  onSelectSection: (section: NavSection) => void;
  dataset: DatasetMeta | undefined;
  report: GovernanceReport | null;
  riskSummary: RiskSummary | null;
  isRunningAudit: boolean;
  onOpenSettings: () => void;
  onOpenHelp: () => void;
  isMobileOpen?: boolean;
  onCloseMobile?: () => void;
}

export const Sidebar: React.FC<SidebarProps> = ({
  activeSection,
  onSelectSection,
  dataset,
  report,
  riskSummary,
  isRunningAudit,
  onOpenSettings,
  onOpenHelp,
  isMobileOpen = false,
  onCloseMobile
}) => {
  const hasDataset = Boolean(dataset);
  const hasAudit = Boolean(report || riskSummary);
  const score = report?.overall_score ?? riskSummary?.overall_score;
  const riskLevel = report?.risk_level ?? riskSummary?.risk_level;

  const workflowItems = [
    {
      id: 'overview' as NavSection,
      label: 'Overview',
      stepNumber: '01',
      icon: LayoutDashboard,
      description: 'Audit status & action plan',
      badge: hasAudit ? 'Active' : 'Ready'
    },
    {
      id: 'dataset' as NavSection,
      label: 'Dataset & Ingestion',
      stepNumber: '02',
      icon: Database,
      description: 'Schema, balance & preview',
      isCompleted: hasDataset,
      badge: hasDataset ? `${dataset?.feature_names?.length || 10} features` : 'Pending'
    },
    {
      id: 'analysis' as NavSection,
      label: 'Analysis Run',
      stepNumber: '03',
      icon: Cpu,
      description: 'Surrogate & audit engine',
      isCompleted: hasAudit,
      badge: isRunningAudit ? 'Running...' : hasAudit ? 'Completed' : 'Ready'
    },
    {
      id: 'results' as NavSection,
      label: 'Audit Results',
      stepNumber: '04',
      icon: Award,
      description: 'Scorecard & risk tier',
      isCompleted: hasAudit,
      badge: score !== undefined ? `${score}/100` : undefined,
      scoreColor: score && score >= 80 ? 'text-emerald-400 bg-emerald-950/60 border-emerald-800/60' : score && score >= 60 ? 'text-amber-400 bg-amber-950/60 border-amber-800/60' : 'text-rose-400 bg-rose-950/60 border-rose-800/60'
    },
    {
      id: 'evidence' as NavSection,
      label: 'Evidence & Verification',
      stepNumber: '05',
      icon: Microscope,
      description: '6 empirical test dimensions',
      isCompleted: hasAudit,
      badge: '6 Dimensions'
    }
  ];

  const governanceItems = [
    {
      id: 'interactive' as NavSection,
      label: 'What-If Sandbox',
      icon: SlidersHorizontal,
      description: 'Counterfactual simulator'
    },
    {
      id: 'reports' as NavSection,
      label: 'Governance Dossier',
      icon: FileText,
      description: 'SR 11-7 & EU AI Act certification',
      badge: hasAudit ? 'Ready' : undefined
    },
    {
      id: 'repository' as NavSection,
      label: 'Audit Repository',
      icon: Archive,
      description: 'Explanation artifact traces'
    }
  ];

  const handleNavClick = (section: NavSection) => {
    onSelectSection(section);
    if (onCloseMobile) onCloseMobile();
  };

  return (
    <aside
      className={`fixed inset-y-0 left-0 z-40 w-64 bg-slate-900 text-slate-300 border-r border-slate-800 flex flex-col transition-transform duration-200 ease-in-out lg:translate-x-0 ${
        isMobileOpen ? 'translate-x-0' : '-translate-x-full'
      }`}
    >
      {/* Brand & Application Identity */}
      <div className="p-4 border-b border-slate-800/90 flex items-center justify-between">
        <div className="flex items-center space-x-3">
          <div className="w-8 h-8 rounded-lg bg-emerald-600 flex items-center justify-center text-slate-950 font-bold shadow-xs">
            <ShieldCheck className="w-5 h-5 text-white" />
          </div>
          <div>
            <h1 className="text-sm font-bold text-white tracking-tight leading-none">
              Explainability Auditor
            </h1>
            <p className="text-[10px] text-slate-400 mt-1 font-mono">
              Model Risk Assurance v1.0
            </p>
          </div>
        </div>
      </div>

      {/* Navigation Container */}
      <div className="flex-1 overflow-y-auto px-3 py-4 space-y-6 scrollbar-thin scrollbar-thumb-slate-800">
        
        {/* Primary Audit Workflow Section */}
        <div>
          <div className="px-3 mb-2 flex items-center justify-between">
            <span className="text-[10px] font-bold font-mono uppercase tracking-wider text-slate-400">
              Audit Workflow
            </span>
            <span className="text-[10px] font-mono text-slate-400">Progression</span>
          </div>

          <nav className="space-y-1">
            {workflowItems.map((item) => {
              const Icon = item.icon;
              const isActive = activeSection === item.id;
              return (
                <button
                  key={item.id}
                  id={`nav-${item.id}`}
                  onClick={() => handleNavClick(item.id)}
                  className={`w-full text-left flex items-center justify-between px-3 py-2 rounded-lg text-xs font-medium transition group cursor-pointer ${
                    isActive
                      ? 'bg-slate-800 text-white font-semibold border-l-2 border-emerald-400 pl-2.5 shadow-xs'
                      : 'text-slate-400 hover:text-slate-200 hover:bg-slate-800/50'
                  }`}
                >
                  <div className="flex items-center space-x-2.5 min-w-0">
                    <span className={`text-[10px] font-mono font-bold ${isActive ? 'text-emerald-400' : 'text-slate-400'}`}>
                      {item.stepNumber}
                    </span>
                    <Icon className={`w-4 h-4 shrink-0 ${isActive ? 'text-emerald-400' : 'text-slate-400 group-hover:text-slate-300'}`} />
                    <span className="truncate">{item.label}</span>
                  </div>

                  {/* Badges / Progression status */}
                  <div className="shrink-0 ml-2">
                    {item.id === 'results' && item.badge ? (
                      <span className={`px-1.5 py-0.5 rounded text-[10px] font-mono font-bold border ${item.scoreColor}`}>
                        {item.badge}
                      </span>
                    ) : item.isCompleted ? (
                      <CheckCircle2 className="w-3.5 h-3.5 text-emerald-500" />
                    ) : item.badge ? (
                      <span className="text-[10px] font-mono text-slate-400 px-1.5 py-0.2 rounded bg-slate-800">
                        {item.badge}
                      </span>
                    ) : null}
                  </div>
                </button>
              );
            })}
          </nav>
        </div>

        {/* Assurance & Governance Tools */}
        <div>
          <div className="px-3 mb-2 flex items-center justify-between">
            <span className="text-[10px] font-bold font-mono uppercase tracking-wider text-slate-400">
              Assurance & Governance
            </span>
          </div>

          <nav className="space-y-1">
            {governanceItems.map((item) => {
              const Icon = item.icon;
              const isActive = activeSection === item.id;
              return (
                <button
                  key={item.id}
                  id={`nav-${item.id}`}
                  onClick={() => handleNavClick(item.id)}
                  className={`w-full text-left flex items-center justify-between px-3 py-2 rounded-lg text-xs font-medium transition group cursor-pointer ${
                    isActive
                      ? 'bg-slate-800 text-white font-semibold border-l-2 border-emerald-400 pl-2.5 shadow-xs'
                      : 'text-slate-400 hover:text-slate-200 hover:bg-slate-800/50'
                  }`}
                >
                  <div className="flex items-center space-x-2.5 min-w-0">
                    <Icon className={`w-4 h-4 shrink-0 ${isActive ? 'text-emerald-400' : 'text-slate-400 group-hover:text-slate-300'}`} />
                    <span className="truncate">{item.label}</span>
                  </div>

                  {item.badge && (
                    <span className="text-[10px] font-mono text-emerald-400 px-1.5 py-0.2 rounded bg-emerald-950/60 border border-emerald-800/60">
                      {item.badge}
                    </span>
                  )}
                </button>
              );
            })}
          </nav>
        </div>

        {/* Active Context Mini-Card */}
        {dataset && (
          <div className="bg-slate-950/60 border border-slate-800/90 rounded-lg p-3 text-[11px] space-y-1.5">
            <div className="text-[10px] uppercase font-mono text-slate-400 font-semibold flex items-center justify-between">
              <span>Target Model</span>
              <span className="text-emerald-400 font-bold">Audited</span>
            </div>
            <div className="font-semibold text-slate-200 truncate">{dataset.name}</div>
            <div className="text-slate-400 flex items-center justify-between text-[10px]">
              <span>{(dataset.domain || 'Domain').split('&')[0].trim()}</span>
              <span>{dataset.total_records?.toLocaleString() || 0} rows</span>
            </div>
          </div>
        )}

      </div>

      {/* Footer Utilities (Settings & Help) */}
      <div className="p-3 border-t border-slate-800/90 space-y-1 bg-slate-950/40">
        <button
          id="btn-sidebar-settings"
          onClick={onOpenSettings}
          className="w-full flex items-center space-x-2.5 px-3 py-1.5 rounded-lg text-xs text-slate-400 hover:text-slate-200 hover:bg-slate-800/50 transition cursor-pointer"
        >
          <Settings className="w-3.5 h-3.5 text-slate-400" />
          <span>Audit Thresholds & Config</span>
        </button>

        <button
          id="btn-sidebar-help"
          onClick={onOpenHelp}
          className="w-full flex items-center space-x-2.5 px-3 py-1.5 rounded-lg text-xs text-slate-400 hover:text-slate-200 hover:bg-slate-800/50 transition cursor-pointer"
        >
          <HelpCircle className="w-3.5 h-3.5 text-slate-400" />
          <span>Assurance Methodology</span>
        </button>
      </div>
    </aside>
  );
};
