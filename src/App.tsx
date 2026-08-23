import React, { useState, useEffect } from 'react';
import { 
  DatasetMeta, 
  ModelMeta, 
  ModelInfo, 
  GovernanceReport, 
  StabilityResult, 
  FidelityResult, 
  ConsistencyResult, 
  DriftResult, 
  ManipulationResult, 
  CoverageResult, 
  RiskSummary 
} from './types';
import { 
  checkBackendHealth, 
  fetchDatasets, 
  fetchSupportedModels, 
  fetchModelInfo, 
  runFullAudit 
} from './api';
import { Sidebar, NavSection } from './components/Sidebar';
import { Header } from './components/Header';
import { OverviewPage } from './components/OverviewPage';
import { DatasetPage } from './components/DatasetPage';
import { AnalysisPage } from './components/AnalysisPage';
import { ResultsPage } from './components/ResultsPage';
import { EvidencePage } from './components/EvidencePage';
import { InteractiveTab } from './components/InteractiveTab';
import { GovernanceReportView } from './components/GovernanceReportView';
import { RepositoryTab } from './components/RepositoryTab';
import { AuditRunningModal } from './components/AuditRunningModal';
import { UploadDatasetModal } from './components/UploadDatasetModal';
import { SettingsModal } from './components/SettingsModal';
import { HelpModal } from './components/HelpModal';

export function App() {
  const [datasets, setDatasets] = useState<DatasetMeta[]>([]);
  const [selectedDatasetId, setSelectedDatasetId] = useState<string>('credit_risk_v32');
  const [models, setModels] = useState<ModelMeta[]>([]);
  const [selectedModelType, setSelectedModelType] = useState<string>('xgboost');
  const [modelInfo, setModelInfo] = useState<ModelInfo | null>(null);
  const [backendHealthy, setBackendHealthy] = useState<boolean>(false);
  
  // Navigation & Modals State
  const [activeSection, setActiveSection] = useState<NavSection>('overview');
  const [activeEvidenceDimension, setActiveEvidenceDimension] = useState<string>('stability');
  const [isMobileNavOpen, setIsMobileNavOpen] = useState<boolean>(false);
  const [isUploadModalOpen, setIsUploadModalOpen] = useState<boolean>(false);
  const [isSettingsModalOpen, setIsSettingsModalOpen] = useState<boolean>(false);
  const [isHelpModalOpen, setIsHelpModalOpen] = useState<boolean>(false);

  // Audit State
  const [isRunningAudit, setIsRunningAudit] = useState<boolean>(false);
  const [currentReport, setCurrentReport] = useState<GovernanceReport | null>(null);
  const [riskSummary, setRiskSummary] = useState<RiskSummary | null>(null);
  const [dimResults, setDimResults] = useState<{
    stability: StabilityResult | null;
    fidelity: FidelityResult | null;
    consistency: ConsistencyResult | null;
    manipulation: ManipulationResult | null;
    drift: DriftResult | null;
    coverage: CoverageResult | null;
  }>({
    stability: null,
    fidelity: null,
    consistency: null,
    manipulation: null,
    drift: null,
    coverage: null
  });

  const [auditError, setAuditError] = useState<string | null>(null);

  // Initial Load: Datasets & Models with retry logic
  useEffect(() => {
    let isMounted = true;
    
    async function init(retries = 5, delay = 400) {
      for (let attempt = 1; attempt <= retries; attempt++) {
        try {
          await checkBackendHealth();
          if (!isMounted) return;
          setBackendHealthy(true);

          const [datasetsRes, modelsRes] = await Promise.all([
            fetchDatasets(),
            fetchSupportedModels()
          ]);

          if (!isMounted) return;
          setDatasets(datasetsRes.datasets || []);
          setModels(modelsRes.models || []);

          if (datasetsRes.datasets && datasetsRes.datasets.length > 0) {
            setSelectedDatasetId(prev => prev || datasetsRes.datasets[0].id);
          }
          if (modelsRes.models && modelsRes.models.length > 0) {
            setSelectedModelType(prev => prev || modelsRes.models[0].id);
          }
          return; // Success
        } catch (err: any) {
          if (attempt < retries) {
            await new Promise(resolve => setTimeout(resolve, delay * attempt));
          } else {
            console.warn('Backend connection initialization notice:', err?.message || err);
            if (isMounted) {
              setBackendHealthy(false);
            }
          }
        }
      }
    }
    init();
    
    return () => {
      isMounted = false;
    };
  }, []);

  // Update Model Info when dataset or model changes
  useEffect(() => {
    if (!selectedDatasetId || !selectedModelType) return;
    async function loadModelInfo() {
      try {
        const info = await fetchModelInfo(selectedDatasetId, selectedModelType);
        setModelInfo(info);
      } catch (e) {
        console.error('Failed to load model info', e);
      }
    }
    loadModelInfo();
  }, [selectedDatasetId, selectedModelType]);

  // Run full audit handler
  const handleRunFullAudit = async () => {
    setIsRunningAudit(true);
    setAuditError(null);
    try {
      const data = await runFullAudit({
        dataset_id: selectedDatasetId,
        model_type: selectedModelType,
        lead_auditor: 'Senior Model Risk Assurance Officer'
      });
      setCurrentReport(data.report);
      setRiskSummary(data.risk_summary);
      setDimResults(data.dimension_results);
    } catch (err: any) {
      console.error('Audit execution error:', err);
      setAuditError(err.message || 'Audit execution failed. Please check backend.');
    } finally {
      setIsRunningAudit(false);
    }
  };

  const handleDatasetUploaded = (newDataset: DatasetMeta) => {
    setDatasets(prev => {
      const filtered = prev.filter(d => d.id !== newDataset.id);
      return [newDataset, ...filtered];
    });
    setSelectedDatasetId(newDataset.id);
    setCurrentReport(null);
    setRiskSummary(null);
    setActiveSection('dataset');
  };

  // Run an initial audit once models/datasets are loaded
  useEffect(() => {
    if (backendHealthy && selectedDatasetId && selectedModelType && !currentReport) {
      handleRunFullAudit();
    }
  }, [backendHealthy, selectedDatasetId, selectedModelType]);

  const selectedDataset = datasets.find(d => d.id === selectedDatasetId);

  // Helper to jump directly into a specific evidence dimension
  const handleInspectDimension = (dimId: string) => {
    setActiveEvidenceDimension(dimId);
    setActiveSection('evidence');
  };

  return (
    <div className="min-h-screen bg-slate-100/80 text-slate-800 flex font-sans antialiased selection:bg-emerald-500/20">
      
      {/* Mobile Backdrop */}
      {isMobileNavOpen && (
        <div 
          onClick={() => setIsMobileNavOpen(false)}
          className="fixed inset-0 bg-slate-950/60 z-30 lg:hidden backdrop-blur-xs"
        />
      )}

      {/* Primary Navigation: Left-Hand Sidebar */}
      <Sidebar
        activeSection={activeSection}
        onSelectSection={setActiveSection}
        dataset={selectedDataset}
        report={currentReport}
        riskSummary={riskSummary}
        isRunningAudit={isRunningAudit}
        onOpenSettings={() => setIsSettingsModalOpen(true)}
        onOpenHelp={() => setIsHelpModalOpen(true)}
        isMobileOpen={isMobileNavOpen}
        onCloseMobile={() => setIsMobileNavOpen(false)}
      />

      {/* Main Content Workspace Column */}
      <div className="flex-1 flex flex-col min-w-0 lg:pl-64">
        
        {/* Contextual Top Header */}
        <Header
          activeSection={activeSection}
          datasets={datasets}
          selectedDatasetId={selectedDatasetId}
          onSelectDataset={setSelectedDatasetId}
          models={models}
          selectedModelType={selectedModelType}
          onSelectModel={setSelectedModelType}
          modelInfo={modelInfo}
          isRunningAudit={isRunningAudit}
          onRunAudit={handleRunFullAudit}
          backendHealthy={backendHealthy}
          onOpenUploadModal={() => setIsUploadModalOpen(true)}
          onOpenSettings={() => setIsSettingsModalOpen(true)}
          onOpenHelp={() => setIsHelpModalOpen(true)}
          onToggleMobileMenu={() => setIsMobileNavOpen(!isMobileNavOpen)}
        />

        {/* Workspace Main Area */}
        <main className="flex-1 p-4 sm:p-6 lg:p-8">
          
          {auditError && (
            <div className="mb-6 p-4 rounded-xl bg-red-50 border border-red-200 text-red-800 text-xs flex items-center justify-between shadow-2xs">
              <div>
                <strong>Audit Notice:</strong> {auditError}
              </div>
              <button
                onClick={() => setAuditError(null)}
                className="text-red-600 hover:text-red-800 font-bold ml-4"
              >
                Dismiss
              </button>
            </div>
          )}

          {/* 1. Overview Page */}
          {activeSection === 'overview' && (
            <OverviewPage
              report={currentReport}
              riskSummary={riskSummary}
              dataset={selectedDataset}
              modelType={selectedModelType}
              modelInfo={modelInfo}
              onNavigateSection={setActiveSection}
              onRunAudit={handleRunFullAudit}
              isRunningAudit={isRunningAudit}
              onInspectDimension={handleInspectDimension}
            />
          )}

          {/* 2. Dataset Page */}
          {activeSection === 'dataset' && (
            <DatasetPage
              dataset={selectedDataset}
              datasets={datasets}
              selectedDatasetId={selectedDatasetId}
              onSelectDataset={setSelectedDatasetId}
              onOpenUploadModal={() => setIsUploadModalOpen(true)}
              modelInfo={modelInfo}
              onNavigateSection={setActiveSection}
            />
          )}

          {/* 3. Analysis Page */}
          {activeSection === 'analysis' && (
            <AnalysisPage
              dataset={selectedDataset}
              modelType={selectedModelType}
              modelInfo={modelInfo}
              report={currentReport}
              riskSummary={riskSummary}
              isRunningAudit={isRunningAudit}
              onRunAudit={handleRunFullAudit}
              onNavigateSection={setActiveSection}
            />
          )}

          {/* 4. Results Page */}
          {activeSection === 'results' && (
            <ResultsPage
              report={currentReport}
              riskSummary={riskSummary}
              dataset={selectedDataset}
              modelType={selectedModelType}
              onNavigateSection={setActiveSection}
              onInspectDimension={handleInspectDimension}
            />
          )}

          {/* 5. Evidence Page */}
          {activeSection === 'evidence' && (
            <EvidencePage
              initialDimension={activeEvidenceDimension}
              datasetId={selectedDatasetId}
              modelType={selectedModelType}
              dataset={selectedDataset}
              dimResults={dimResults}
            />
          )}

          {/* 6. What-If Sandbox */}
          {activeSection === 'interactive' && (
            <div className="max-w-6xl mx-auto">
              <InteractiveTab
                dataset={selectedDataset}
                datasetId={selectedDatasetId}
                modelType={selectedModelType}
              />
            </div>
          )}

          {/* 7. Governance Dossier */}
          {activeSection === 'reports' && (
            <div className="max-w-6xl mx-auto">
              <GovernanceReportView
                currentReport={currentReport}
                dataset={selectedDataset}
                modelType={selectedModelType}
              />
            </div>
          )}

          {/* 8. Audit Repository */}
          {activeSection === 'repository' && (
            <div className="max-w-6xl mx-auto">
              <RepositoryTab
                dataset={selectedDataset}
                modelType={selectedModelType}
              />
            </div>
          )}

        </main>

        {/* Global Footer */}
        <footer className="bg-white border-t border-slate-200 text-xs text-slate-500 py-3.5 mt-auto">
          <div className="px-4 sm:px-6 lg:px-8 flex flex-col sm:flex-row items-center justify-between gap-2">
            <div className="flex items-center space-x-2">
              <span className="font-bold text-slate-800 font-mono">Explainability Auditor</span>
              <span>•</span>
              <span>Supervisory Model Risk & XAI Assurance</span>
            </div>
            <div className="flex items-center space-x-3 text-[11px] font-mono text-slate-500">
              <span>Dual Explainer: <strong>TreeSHAP / KernelSHAP & LIME</strong></span>
              <span>•</span>
              <span>Framework: <strong>Federal Reserve SR 11-7 / EU AI Act Ready</strong></span>
            </div>
          </div>
        </footer>

      </div>

      {/* Execution Progress Modal */}
      <AuditRunningModal isOpen={isRunningAudit} />

      {/* Custom Dataset Upload Modal */}
      <UploadDatasetModal
        isOpen={isUploadModalOpen}
        onClose={() => setIsUploadModalOpen(false)}
        onDatasetUploaded={handleDatasetUploaded}
      />

      {/* Settings Modal */}
      <SettingsModal
        isOpen={isSettingsModalOpen}
        onClose={() => setIsSettingsModalOpen(false)}
      />

      {/* Help & Methodology Modal */}
      <HelpModal
        isOpen={isHelpModalOpen}
        onClose={() => setIsHelpModalOpen(false)}
      />

    </div>
  );
}

export default App;
