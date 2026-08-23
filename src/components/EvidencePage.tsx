import React, { useState, useEffect } from 'react';
import { 
  Zap, 
  BarChart3, 
  GitCompare, 
  Sliders, 
  Activity, 
  Clock, 
  Microscope,
  Info,
  ChevronRight
} from 'lucide-react';
import { 
  StabilityResult, 
  FidelityResult, 
  ConsistencyResult, 
  DriftResult, 
  ManipulationResult, 
  CoverageResult, 
  DatasetMeta 
} from '../types';
import { StabilityTab } from './StabilityTab';
import { FidelityTab } from './FidelityTab';
import { ConsistencyTab } from './ConsistencyTab';
import { ManipulationTab } from './ManipulationTab';
import { DriftTab } from './DriftTab';
import { CoverageTab } from './CoverageTab';

interface EvidencePageProps {
  initialDimension?: string;
  datasetId: string;
  modelType: string;
  dataset: DatasetMeta | undefined;
  dimResults: {
    stability: StabilityResult | null;
    fidelity: FidelityResult | null;
    consistency: ConsistencyResult | null;
    manipulation: ManipulationResult | null;
    drift: DriftResult | null;
    coverage: CoverageResult | null;
  };
}

export const EvidencePage: React.FC<EvidencePageProps> = ({
  initialDimension = 'stability',
  datasetId,
  modelType,
  dataset,
  dimResults
}) => {
  const [selectedDimension, setSelectedDimension] = useState<string>(initialDimension);

  useEffect(() => {
    if (initialDimension) {
      setSelectedDimension(initialDimension);
    }
  }, [initialDimension]);

  const dimensionTabs = [
    { id: 'stability', label: '01. Stability', icon: Zap, weight: '25%' },
    { id: 'fidelity', label: '02. Fidelity', icon: BarChart3, weight: '25%' },
    { id: 'consistency', label: '03. Consistency', icon: GitCompare, weight: '15%' },
    { id: 'manipulation', label: '04. Manipulation', icon: Sliders, weight: '20%' },
    { id: 'drift', label: '05. Drift', icon: Activity, weight: '10%' },
    { id: 'coverage', label: '06. Coverage', icon: Clock, weight: '5%' },
  ];

  return (
    <div className="space-y-6 max-w-6xl mx-auto">
      
      {/* Evidence Dimension Sub-Navigation Tabs */}
      <div className="bg-white border border-slate-200 rounded-xl p-2 shadow-xs">
        <div className="flex items-center justify-between px-2 py-1 text-xs text-slate-500 border-b border-slate-100 mb-2">
          <span className="font-bold font-mono uppercase tracking-wider text-slate-600">
            Empirical Evidence Dimensions
          </span>
          <span className="font-mono text-[11px]">Finding → Supporting Metric → Analysis</span>
        </div>

        <div className="grid grid-cols-2 sm:grid-cols-3 lg:grid-cols-6 gap-1.5">
          {dimensionTabs.map((tab) => {
            const Icon = tab.icon;
            const isActive = selectedDimension === tab.id;
            return (
              <button
                key={tab.id}
                id={`evidence-tab-${tab.id}`}
                onClick={() => setSelectedDimension(tab.id)}
                className={`flex items-center justify-between px-3 py-2 rounded-lg text-xs font-semibold transition cursor-pointer ${
                  isActive
                    ? 'bg-slate-900 text-white shadow-xs'
                    : 'text-slate-600 hover:text-slate-900 hover:bg-slate-100'
                }`}
              >
                <div className="flex items-center space-x-1.5 min-w-0">
                  <Icon className={`w-3.5 h-3.5 shrink-0 ${isActive ? 'text-emerald-400' : 'text-slate-500'}`} />
                  <span className="truncate">{tab.label}</span>
                </div>
                <span className={`text-[10px] font-mono ml-1 ${isActive ? 'text-slate-400' : 'text-slate-400'}`}>
                  {tab.weight}
                </span>
              </button>
            );
          })}
        </div>
      </div>

      {/* Render Active Dimension's Empirical Content */}
      <div className="transition-opacity duration-150">
        {selectedDimension === 'stability' && (
          <StabilityTab
            initialResult={dimResults.stability}
            datasetId={datasetId}
            modelType={modelType}
            dataset={dataset}
          />
        )}

        {selectedDimension === 'fidelity' && (
          <FidelityTab
            initialResult={dimResults.fidelity}
            datasetId={datasetId}
            modelType={modelType}
            dataset={dataset}
          />
        )}

        {selectedDimension === 'consistency' && (
          <ConsistencyTab
            initialResult={dimResults.consistency}
            datasetId={datasetId}
            modelType={modelType}
            dataset={dataset}
          />
        )}

        {selectedDimension === 'manipulation' && (
          <ManipulationTab
            initialResult={dimResults.manipulation}
            datasetId={datasetId}
            modelType={modelType}
            dataset={dataset}
          />
        )}

        {selectedDimension === 'drift' && (
          <DriftTab
            initialResult={dimResults.drift}
            datasetId={datasetId}
            modelType={modelType}
            dataset={dataset}
          />
        )}

        {selectedDimension === 'coverage' && (
          <CoverageTab
            initialResult={dimResults.coverage}
            datasetId={datasetId}
            modelType={modelType}
            dataset={dataset}
          />
        )}
      </div>

    </div>
  );
};
