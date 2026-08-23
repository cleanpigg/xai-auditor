import React, { useState, useRef } from 'react';
import { 
  UploadCloud, 
  FileText, 
  Sparkles, 
  CheckCircle2, 
  AlertCircle, 
  X, 
  Database, 
  Layers, 
  Table, 
  ChevronRight,
  Loader2
} from 'lucide-react';
import { previewDataset, uploadDataset } from '../api';
import { DatasetMeta, DatasetPreviewResult } from '../types';

interface UploadDatasetModalProps {
  isOpen: boolean;
  onClose: () => void;
  onDatasetUploaded: (newDataset: DatasetMeta) => void;
}

const SAMPLE_TEMPLATES = [
  {
    id: 'customer_churn',
    name: 'Customer Subscription Churn',
    domain: 'Telecom & SaaS',
    description: 'Predicts whether a subscriber will cancel service based on tenure, monthly charges, and support tickets.',
    target_col: 'churned',
    target_labels: ['Active Subscriber', 'Churned Customer'],
    csv: `tenure_months,monthly_charges,total_charges,contract_type,tech_support_calls,streaming_service,paperless_billing,payment_delayed_count,churned
1,70.35,70.35,Month-to-Month,4,0,1,2,1
34,56.95,1889.5,One year,0,0,0,0,0
2,53.85,108.15,Month-to-Month,2,0,1,1,1
45,42.3,1840.75,One year,1,0,0,0,0
8,70.7,565.6,Month-to-Month,3,0,1,1,1
22,89.1,1949.4,Month-to-Month,1,1,1,0,1
10,29.75,301.9,Month-to-Month,0,0,0,0,0
28,104.8,3046.05,Month-to-Month,2,1,1,1,1
62,56.15,3487.95,Two year,0,0,0,0,0
13,49.95,649.35,Month-to-Month,1,0,1,0,0
16,18.95,326.8,Two year,0,0,0,0,0
58,100.35,5681.1,One year,1,1,1,0,0
49,103.7,5036.3,Month-to-Month,3,1,1,1,1
25,20.65,522.45,Month-to-Month,0,0,1,0,0
69,113.25,7895.15,Two year,0,1,1,0,0
3,75.9,235.6,Month-to-Month,2,1,1,2,1
71,105.4,7489.45,Two year,0,1,0,0,0
63,68.8,4355.8,Two year,1,1,0,0,0
4,20.4,85.1,Month-to-Month,0,0,0,1,0
12,84.45,1015.35,Month-to-Month,2,1,1,1,1
43,108.15,4600.7,One year,1,1,1,0,0
60,115.8,7001.25,Two year,0,1,1,0,0
5,99.65,498.25,Month-to-Month,3,1,1,2,1
38,89.1,3385.8,Month-to-Month,1,1,1,0,0
18,95.5,1719.0,Month-to-Month,2,1,1,1,1
29,60.05,1741.45,One year,0,0,1,0,0
9,79.85,718.65,Month-to-Month,3,0,1,2,1
66,105.65,6886.25,Two year,0,1,1,0,0
15,64.4,966.0,Month-to-Month,1,0,0,0,0
52,80.55,4188.6,One year,0,1,0,0,0`
  },
  {
    id: 'employee_turnover',
    name: 'Employee Attrition Risk',
    domain: 'Human Resources & Talent',
    description: 'Forecasts workforce flight risk using job satisfaction, overtime hours, salary level, and tenure metrics.',
    target_col: 'left_company',
    target_labels: ['Retained Employee', 'Voluntary Resignation'],
    csv: `satisfaction_score,last_evaluation,project_count,average_monthly_hours,years_at_company,work_accident,promotion_last_5years,salary_level,left_company
0.38,0.53,2,157,3,0,0,low,1
0.8,0.86,5,262,6,0,0,medium,1
0.11,0.88,7,272,4,0,0,medium,1
0.72,0.87,5,223,5,0,0,low,1
0.37,0.52,2,159,3,0,0,low,1
0.41,0.5,2,153,3,0,0,low,1
0.1,0.77,6,247,4,0,0,low,1
0.92,0.85,5,259,5,0,0,low,1
0.89,1.0,5,224,5,0,0,low,1
0.44,0.48,2,156,3,0,0,low,1
0.77,0.96,6,251,4,0,0,medium,0
0.61,0.89,4,193,3,0,0,high,0
0.84,0.99,4,277,3,0,0,medium,0
0.58,0.74,4,215,3,0,0,low,0
0.99,0.72,5,243,3,0,0,medium,0
0.64,0.58,3,180,2,0,0,medium,0
0.75,0.73,4,204,4,0,0,low,0
0.11,0.81,6,305,4,0,0,low,1
0.82,0.91,5,232,5,0,0,low,1
0.45,0.54,2,135,3,0,0,low,1
0.74,0.88,5,249,5,0,0,low,1
0.56,0.68,3,178,3,0,0,medium,0
0.88,0.82,4,210,4,0,0,high,0
0.68,0.9,4,235,3,0,0,medium,0
0.1,0.84,6,280,4,0,0,low,1
0.4,0.51,2,145,3,0,0,low,1
0.85,0.93,5,240,5,0,0,low,1
0.65,0.71,3,190,3,0,0,low,0
0.72,0.65,4,185,2,0,0,medium,0
0.9,0.95,4,220,3,0,0,high,0`
  }
];

export const UploadDatasetModal: React.FC<UploadDatasetModalProps> = ({
  isOpen,
  onClose,
  onDatasetUploaded
}) => {
  const [activeTab, setActiveTab] = useState<'upload' | 'paste' | 'templates'>('upload');
  const [selectedFile, setSelectedFile] = useState<File | null>(null);
  const [pastedCsv, setPastedCsv] = useState<string>('');
  const [datasetName, setDatasetName] = useState<string>('');
  const [datasetDomain, setDatasetDomain] = useState<string>('');
  const [datasetDescription, setDatasetDescription] = useState<string>('');
  const [targetColumn, setTargetColumn] = useState<string>('');
  const [negLabel, setNegLabel] = useState<string>('Negative Class (0)');
  const [posLabel, setPosLabel] = useState<string>('Positive Class (1)');

  const [previewData, setPreviewData] = useState<DatasetPreviewResult | null>(null);
  const [isPreviewLoading, setIsPreviewLoading] = useState<boolean>(false);
  const [isUploading, setIsUploading] = useState<boolean>(false);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);

  const fileInputRef = useRef<HTMLInputElement>(null);

  if (!isOpen) return null;

  const handleFileChange = async (e: React.ChangeEvent<HTMLInputElement>) => {
    if (e.target.files && e.target.files[0]) {
      const file = e.target.files[0];
      setSelectedFile(file);
      setErrorMsg(null);
      
      const cleanName = file.name.replace(/\.[^/.]+$/, "").replace(/[-_]/g, " ");
      setDatasetName(cleanName.charAt(0).toUpperCase() + cleanName.slice(1));
      if (!datasetDomain) setDatasetDomain('User Analytics');

      await triggerPreview({ file });
    }
  };

  const handleDrop = async (e: React.DragEvent) => {
    e.preventDefault();
    if (e.dataTransfer.files && e.dataTransfer.files[0]) {
      const file = e.dataTransfer.files[0];
      if (!file.name.endsWith('.csv')) {
        setErrorMsg('Please upload a valid .csv file.');
        return;
      }
      setSelectedFile(file);
      setErrorMsg(null);
      const cleanName = file.name.replace(/\.[^/.]+$/, "").replace(/[-_]/g, " ");
      setDatasetName(cleanName.charAt(0).toUpperCase() + cleanName.slice(1));
      if (!datasetDomain) setDatasetDomain('User Analytics');

      await triggerPreview({ file });
    }
  };

  const triggerPreview = async (params: { file?: File; csv_text?: string }) => {
    setIsPreviewLoading(true);
    setErrorMsg(null);
    try {
      const res = await previewDataset(params);
      setPreviewData(res);
      setTargetColumn(res.suggested_target);
    } catch (err: any) {
      setErrorMsg(err.message || 'Failed to inspect dataset columns.');
      setPreviewData(null);
    } finally {
      setIsPreviewLoading(false);
    }
  };

  const handleLoadTemplate = async (template: typeof SAMPLE_TEMPLATES[0]) => {
    setPastedCsv(template.csv);
    setDatasetName(template.name);
    setDatasetDomain(template.domain);
    setDatasetDescription(template.description);
    setNegLabel(template.target_labels[0]);
    setPosLabel(template.target_labels[1]);
    setActiveTab('paste');
    setSelectedFile(null);
    await triggerPreview({ csv_text: template.csv });
  };

  const handleConfirmUpload = async () => {
    if (!datasetName.trim()) {
      setErrorMsg('Please provide a name for the dataset.');
      return;
    }
    if (!targetColumn) {
      setErrorMsg('Please select a target column for classification.');
      return;
    }

    setIsUploading(true);
    setErrorMsg(null);

    try {
      const payload: any = {
        name: datasetName.trim(),
        domain: datasetDomain.trim() || 'Custom Analytics',
        description: datasetDescription.trim() || `User-uploaded dataset with ${previewData?.total_rows || 0} instances.`,
        target_col: targetColumn,
        target_labels: [negLabel.trim() || 'Class 0', posLabel.trim() || 'Class 1']
      };

      if (selectedFile) {
        payload.file = selectedFile;
      } else if (pastedCsv.trim()) {
        payload.csv_text = pastedCsv.trim();
      } else {
        setErrorMsg('Please select a file or enter CSV data.');
        setIsUploading(false);
        return;
      }

      const res = await uploadDataset(payload);
      if (res.success && res.dataset) {
        onDatasetUploaded(res.dataset);
        onClose();
      }
    } catch (err: any) {
      setErrorMsg(err.message || 'Failed to train and register dataset.');
    } finally {
      setIsUploading(false);
    }
  };

  return (
    <div className="fixed inset-0 z-50 flex items-center justify-center p-4 bg-slate-950/80 backdrop-blur-sm animate-in fade-in duration-200">
      <div className="bg-slate-900 border border-slate-700/80 rounded-2xl w-full max-w-4xl max-h-[92vh] flex flex-col shadow-2xl overflow-hidden text-slate-200">
        
        {/* Modal Header */}
        <div className="px-6 py-4 border-b border-slate-800 flex items-center justify-between bg-slate-900/90">
          <div className="flex items-center space-x-3">
            <div className="p-2 rounded-xl bg-teal-500/10 text-teal-400 border border-teal-500/20">
              <UploadCloud className="w-5 h-5" />
            </div>
            <div>
              <h2 className="text-base font-bold text-white flex items-center gap-2">
                Upload Custom Dataset
                <span className="text-[10px] uppercase font-semibold px-2 py-0.5 rounded-full bg-teal-500/10 text-teal-400 border border-teal-500/20">
                  Instant XAI Training
                </span>
              </h2>
              <p className="text-xs text-slate-400">
                Upload your CSV data to train machine learning models and run explainability assurance audits.
              </p>
            </div>
          </div>
          <button
            onClick={onClose}
            className="p-1.5 rounded-lg hover:bg-slate-800 text-slate-400 hover:text-white transition"
          >
            <X className="w-5 h-5" />
          </button>
        </div>

        {/* Modal Body */}
        <div className="flex-1 overflow-y-auto p-6 space-y-6">
          
          {/* Navigation Tabs */}
          <div className="flex items-center space-x-2 border-b border-slate-800 pb-3">
            <button
              onClick={() => setActiveTab('upload')}
              className={`px-3 py-1.5 rounded-lg text-xs font-semibold flex items-center gap-2 transition ${
                activeTab === 'upload'
                  ? 'bg-teal-500 text-slate-950 shadow-md shadow-teal-500/20'
                  : 'bg-slate-800/80 text-slate-400 hover:text-white hover:bg-slate-800'
              }`}
            >
              <UploadCloud className="w-3.5 h-3.5" />
              Upload .CSV File
            </button>
            <button
              onClick={() => setActiveTab('paste')}
              className={`px-3 py-1.5 rounded-lg text-xs font-semibold flex items-center gap-2 transition ${
                activeTab === 'paste'
                  ? 'bg-teal-500 text-slate-950 shadow-md shadow-teal-500/20'
                  : 'bg-slate-800/80 text-slate-400 hover:text-white hover:bg-slate-800'
              }`}
            >
              <FileText className="w-3.5 h-3.5" />
              Paste CSV / Text
            </button>
            <button
              onClick={() => setActiveTab('templates')}
              className={`px-3 py-1.5 rounded-lg text-xs font-semibold flex items-center gap-2 transition ${
                activeTab === 'templates'
                  ? 'bg-teal-500 text-slate-950 shadow-md shadow-teal-500/20'
                  : 'bg-slate-800/80 text-slate-400 hover:text-white hover:bg-slate-800'
              }`}
            >
              <Sparkles className="w-3.5 h-3.5 text-amber-400" />
              Sample Datasets
            </button>
          </div>

          {/* Tab 1: Upload File */}
          {activeTab === 'upload' && (
            <div>
              <input 
                type="file" 
                ref={fileInputRef} 
                accept=".csv" 
                onChange={handleFileChange} 
                className="hidden" 
              />
              <div
                onDragOver={(e) => e.preventDefault()}
                onDrop={handleDrop}
                onClick={() => fileInputRef.current?.click()}
                className={`border-2 border-dashed rounded-xl p-8 text-center cursor-pointer transition flex flex-col items-center justify-center ${
                  selectedFile
                    ? 'border-teal-500/50 bg-teal-500/5'
                    : 'border-slate-700 hover:border-slate-500 bg-slate-800/30 hover:bg-slate-800/50'
                }`}
              >
                <div className="w-12 h-12 rounded-xl bg-slate-800 border border-slate-700 flex items-center justify-center mb-3 text-teal-400">
                  <UploadCloud className="w-6 h-6" />
                </div>
                {selectedFile ? (
                  <div className="space-y-1">
                    <p className="text-sm font-semibold text-white">{selectedFile.name}</p>
                    <p className="text-xs text-slate-400">{(selectedFile.size / 1024).toFixed(1)} KB • Click or drag to replace</p>
                  </div>
                ) : (
                  <div className="space-y-1">
                    <p className="text-sm font-semibold text-white">Click to browse or drag & drop CSV file</p>
                    <p className="text-xs text-slate-400">Supports standard comma-separated tabular datasets (.csv)</p>
                  </div>
                )}
              </div>
            </div>
          )}

          {/* Tab 2: Paste CSV */}
          {activeTab === 'paste' && (
            <div className="space-y-2">
              <label className="block text-xs font-semibold text-slate-300">
                Raw CSV Data (include header row):
              </label>
              <textarea
                rows={6}
                value={pastedCsv}
                onChange={(e) => setPastedCsv(e.target.value)}
                placeholder="feature_1,feature_2,feature_3,target&#10;10.5,0.82,100,0&#10;14.2,0.45,250,1"
                className="w-full bg-slate-950 border border-slate-700 rounded-xl p-3 font-mono text-xs text-slate-200 focus:outline-none focus:border-teal-500"
              />
              <button
                type="button"
                onClick={() => triggerPreview({ csv_text: pastedCsv })}
                disabled={!pastedCsv.trim() || isPreviewLoading}
                className="px-3 py-1.5 bg-slate-800 hover:bg-slate-700 disabled:opacity-50 text-xs font-medium text-white rounded-lg transition"
              >
                {isPreviewLoading ? 'Inspecting Columns...' : 'Parse & Inspect Columns'}
              </button>
            </div>
          )}

          {/* Tab 3: Sample Templates */}
          {activeTab === 'templates' && (
            <div className="grid grid-cols-1 md:grid-cols-2 gap-3.5">
              {SAMPLE_TEMPLATES.map((tmpl) => (
                <div
                  key={tmpl.id}
                  onClick={() => handleLoadTemplate(tmpl)}
                  className="bg-slate-800/60 border border-slate-700/70 hover:border-teal-500/50 p-4 rounded-xl cursor-pointer transition hover:bg-slate-800 group"
                >
                  <div className="flex items-center justify-between mb-2">
                    <span className="text-[10px] font-semibold px-2 py-0.5 rounded-full bg-teal-500/10 text-teal-400 border border-teal-500/20">
                      {tmpl.domain}
                    </span>
                    <ChevronRight className="w-4 h-4 text-slate-500 group-hover:text-teal-400 transition" />
                  </div>
                  <h3 className="text-sm font-bold text-white group-hover:text-teal-300 transition">
                    {tmpl.name}
                  </h3>
                  <p className="text-xs text-slate-400 mt-1 line-clamp-2">
                    {tmpl.description}
                  </p>
                  <div className="mt-3 text-[11px] text-slate-400 font-mono flex items-center gap-1">
                    <span className="text-slate-500">Target:</span> {tmpl.target_col} ({tmpl.target_labels[1]})
                  </div>
                </div>
              ))}
            </div>
          )}

          {/* Loading Indicator */}
          {isPreviewLoading && (
            <div className="flex items-center justify-center p-6 space-x-3 text-xs text-teal-400 bg-teal-500/5 border border-teal-500/20 rounded-xl">
              <Loader2 className="w-4 h-4 animate-spin" />
              <span>Analyzing columns, calculating distributions, and detecting target feature...</span>
            </div>
          )}

          {/* Dataset Configuration & Preview Section */}
          {previewData && (
            <div className="space-y-4 pt-2 border-t border-slate-800 animate-in fade-in duration-300">
              
              <div className="flex items-center justify-between">
                <h3 className="text-xs font-bold uppercase tracking-wider text-slate-400 flex items-center gap-1.5">
                  <Database className="w-3.5 h-3.5 text-teal-400" />
                  Dataset Configuration & Target Binding
                </h3>
                <span className="text-xs text-slate-400 font-mono">
                  {previewData.total_rows} rows • {previewData.total_columns} columns
                </span>
              </div>

              {/* Form Metadata Fields */}
              <div className="grid grid-cols-1 md:grid-cols-2 gap-3">
                <div>
                  <label className="block text-xs font-semibold text-slate-300 mb-1">
                    Dataset Name:
                  </label>
                  <input
                    type="text"
                    value={datasetName}
                    onChange={(e) => setDatasetName(e.target.value)}
                    placeholder="e.g. Telecommunication Churn Analysis"
                    className="w-full bg-slate-800 border border-slate-700 rounded-lg px-3 py-2 text-xs text-white focus:outline-none focus:border-teal-500"
                  />
                </div>
                <div>
                  <label className="block text-xs font-semibold text-slate-300 mb-1">
                    Domain / Sector:
                  </label>
                  <input
                    type="text"
                    value={datasetDomain}
                    onChange={(e) => setDatasetDomain(e.target.value)}
                    placeholder="e.g. Customer Relationship Management"
                    className="w-full bg-slate-800 border border-slate-700 rounded-lg px-3 py-2 text-xs text-white focus:outline-none focus:border-teal-500"
                  />
                </div>
              </div>

              {/* Target Column Selector */}
              <div className="bg-slate-800/60 border border-slate-700/80 rounded-xl p-4 space-y-3">
                <div className="grid grid-cols-1 md:grid-cols-3 gap-3">
                  <div>
                    <label className="block text-xs font-semibold text-teal-300 mb-1">
                      Classification Target Column:
                    </label>
                    <select
                      value={targetColumn}
                      onChange={(e) => setTargetColumn(e.target.value)}
                      className="w-full bg-slate-900 border border-teal-500/50 rounded-lg px-3 py-2 text-xs font-medium text-white focus:outline-none"
                    >
                      {previewData.columns.map((col) => (
                        <option key={col.name} value={col.name}>
                          {col.name} ({col.type}, {col.unique_count} unique) {col.is_likely_target ? '★ Recommended' : ''}
                        </option>
                      ))}
                    </select>
                  </div>
                  <div>
                    <label className="block text-xs font-semibold text-slate-300 mb-1">
                      Negative Class Label (0):
                    </label>
                    <input
                      type="text"
                      value={negLabel}
                      onChange={(e) => setNegLabel(e.target.value)}
                      placeholder="e.g. Retained / Non-Default"
                      className="w-full bg-slate-900 border border-slate-700 rounded-lg px-3 py-2 text-xs text-white focus:outline-none focus:border-teal-500"
                    />
                  </div>
                  <div>
                    <label className="block text-xs font-semibold text-slate-300 mb-1">
                      Positive / Risk Class Label (1):
                    </label>
                    <input
                      type="text"
                      value={posLabel}
                      onChange={(e) => setPosLabel(e.target.value)}
                      placeholder="e.g. Churned / Default"
                      className="w-full bg-slate-900 border border-slate-700 rounded-lg px-3 py-2 text-xs text-white focus:outline-none focus:border-teal-500"
                    />
                  </div>
                </div>
              </div>

              {/* Preview Table */}
              <div>
                <label className="block text-xs font-semibold text-slate-400 mb-1.5 flex items-center gap-1">
                  <Table className="w-3.5 h-3.5" />
                  First 5 Rows Data Preview:
                </label>
                <div className="overflow-x-auto rounded-lg border border-slate-800 bg-slate-950">
                  <table className="w-full text-[11px] text-left text-slate-300">
                    <thead className="bg-slate-900 text-slate-400 font-mono text-[10px] uppercase border-b border-slate-800">
                      <tr>
                        {previewData.columns.map((c) => (
                          <th key={c.name} className={`px-3 py-2 ${c.name === targetColumn ? 'text-teal-400 bg-teal-950/40' : ''}`}>
                            {c.name}
                          </th>
                        ))}
                      </tr>
                    </thead>
                    <tbody className="divide-y divide-slate-800/60 font-mono">
                      {previewData.preview_rows.map((row, idx) => (
                        <tr key={idx} className="hover:bg-slate-900/40">
                          {previewData.columns.map((c) => (
                            <td key={c.name} className={`px-3 py-1.5 ${c.name === targetColumn ? 'text-teal-300 font-bold bg-teal-950/20' : ''}`}>
                              {String(row[c.name] ?? '-')}
                            </td>
                          ))}
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              </div>

            </div>
          )}

          {/* Error Message Display */}
          {errorMsg && (
            <div className="p-3.5 rounded-xl bg-rose-500/10 border border-rose-500/30 text-rose-300 text-xs flex items-center gap-2">
              <AlertCircle className="w-4 h-4 shrink-0 text-rose-400" />
              <span>{errorMsg}</span>
            </div>
          )}

        </div>

        {/* Modal Footer */}
        <div className="px-6 py-4 border-t border-slate-800 bg-slate-900 flex items-center justify-between">
          <button
            type="button"
            onClick={onClose}
            className="px-4 py-2 text-xs font-semibold text-slate-400 hover:text-white transition"
          >
            Cancel
          </button>

          <button
            type="button"
            onClick={handleConfirmUpload}
            disabled={!previewData || isUploading}
            className="px-5 py-2.5 rounded-xl bg-gradient-to-r from-teal-500 to-emerald-500 hover:from-teal-400 hover:to-emerald-400 disabled:opacity-50 disabled:cursor-not-allowed text-slate-950 font-bold text-xs shadow-lg shadow-teal-500/20 flex items-center gap-2 transition"
          >
            {isUploading ? (
              <>
                <Loader2 className="w-4 h-4 animate-spin" />
                Training Baseline Models & XAI Pipelines...
              </>
            ) : (
              <>
                <CheckCircle2 className="w-4 h-4" />
                Upload & Train Explainability Pipeline
              </>
            )}
          </button>
        </div>

      </div>
    </div>
  );
};
