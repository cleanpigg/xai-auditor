import express, { Request, Response } from 'express';
import path from 'path';
import multer from 'multer';
import { getAllDatasets, getDatasetById, parseAndRegisterCsv } from './server/data/datasets';
import { SUPPORTED_MODELS, getModelInfo, getOrTrainModel } from './server/models/modelEngine';
import { generateExplanation } from './server/xai/xaiEngine';
import { runStabilityAuditEngine } from './server/auditors/stabilityAuditor';
import { runFidelityAuditEngine } from './server/auditors/fidelityAuditor';
import { runConsistencyAuditEngine } from './server/auditors/consistencyAuditor';
import { runManipulationAuditEngine } from './server/auditors/manipulationAuditor';
import { runDriftAuditEngine } from './server/auditors/driftAuditor';
import { runCoverageAuditEngine } from './server/auditors/coverageAuditor';
import { 
  executeFullAudit, 
  getAuditReportsHistory, 
  getAuditReportDetail, 
  queryExplanationRepository 
} from './server/reports/governanceEngine';

const PORT = 3000;
const upload = multer({ storage: multer.memoryStorage(), limits: { fileSize: 20 * 1024 * 1024 } });

async function startServer() {
  const app = express();

  app.use(express.json({ limit: '50mb' }));
  app.use(express.urlencoded({ extended: true, limit: '50mb' }));

  // API Router
  const api = express.Router();

  // 1. Health check
  api.get('/health', (req: Request, res: Response) => {
    res.json({
      status: 'ok',
      engine: 'Explainability-Auditor-Engine-v2.4',
      framework: 'SR 11-7 / EU AI Act NIST-AIR',
      uptime: process.uptime(),
      timestamp: new Date().toISOString()
    });
  });

  // 2. Datasets
  api.get('/datasets', (req: Request, res: Response) => {
    try {
      const datasets = getAllDatasets();
      res.json({ datasets });
    } catch (err: any) {
      res.status(500).json({ error: err.message || 'Failed to fetch datasets' });
    }
  });

  // Preview Dataset
  api.post('/datasets/preview', upload.single('file'), (req: Request, res: Response) => {
    try {
      let csvContent = '';
      if (req.file) {
        csvContent = req.file.buffer.toString('utf-8');
      } else if (req.body.csv_text) {
        csvContent = req.body.csv_text;
      } else if (req.body.json_data && Array.isArray(req.body.json_data)) {
        const data = req.body.json_data;
        if (data.length > 0) {
          const keys = Object.keys(data[0]);
          csvContent = keys.join(',') + '\n' + data.map(r => keys.map(k => r[k] ?? '').join(',')).join('\n');
        }
      }

      if (!csvContent) {
        return res.status(400).json({ error: 'No CSV file content, csv_text, or json_data provided.' });
      }

      const lines = csvContent.trim().split(/\r?\n/).filter(l => l.trim().length > 0);
      if (lines.length < 2) {
        return res.status(400).json({ error: 'CSV file must have at least a header row and 1 data row.' });
      }

      const headers = lines[0].split(',').map(h => h.trim().replace(/^"|"$/g, ''));
      const sampleRows: Record<string, any>[] = [];

      for (let i = 1; i < Math.min(20, lines.length); i++) {
        const parts = lines[i].split(',').map(p => p.trim().replace(/^"|"$/g, ''));
        const row: Record<string, any> = {};
        headers.forEach((h, idx) => {
          row[h] = parts[idx] ?? '';
        });
        sampleRows.push(row);
      }

      // Column statistics
      const totalRows = lines.length - 1;
      let suggestedTarget = headers[headers.length - 1];

      const columns = headers.map(h => {
        let nullCount = 0;
        let numericCount = 0;
        const distinct = new Set<string>();
        const sampleValues: string[] = [];

        sampleRows.forEach(r => {
          const val = r[h];
          if (val === undefined || val === '') {
            nullCount++;
          } else {
            distinct.add(val);
            if (sampleValues.length < 4 && !sampleValues.includes(val)) {
              sampleValues.push(val);
            }
            if (!isNaN(Number(val))) {
              numericCount++;
            }
          }
        });

        const isNumeric = (numericCount / Math.max(1, sampleRows.length)) > 0.8;
        const isLikelyTarget = (distinct.size === 2 || /target|label|risk|default|fraud|readmit|churn|status/i.test(h));
        if (isLikelyTarget) {
          suggestedTarget = h;
        }

        return {
          name: h,
          type: isNumeric ? ('numeric' as const) : ('categorical' as const),
          unique_count: distinct.size,
          null_count: nullCount,
          sample_values: sampleValues,
          is_likely_target: isLikelyTarget
        };
      });

      res.json({
        total_rows: totalRows,
        total_columns: headers.length,
        columns,
        preview_rows: sampleRows.slice(0, 8),
        suggested_target: suggestedTarget
      });
    } catch (err: any) {
      res.status(400).json({ error: err.message || 'Failed to parse CSV dataset.' });
    }
  });

  // Upload and Ingest Dataset
  api.post('/datasets/upload', upload.single('file'), (req: Request, res: Response) => {
    try {
      let csvContent = '';
      if (req.file) {
        csvContent = req.file.buffer.toString('utf-8');
      } else if (req.body.csv_text) {
        csvContent = req.body.csv_text;
      }

      if (!csvContent) {
        return res.status(400).json({ error: 'No CSV file or data provided.' });
      }

      let targetLabels: string[] | undefined = undefined;
      if (req.body.target_labels) {
        if (typeof req.body.target_labels === 'string') {
          try {
            targetLabels = JSON.parse(req.body.target_labels);
          } catch {
            targetLabels = req.body.target_labels.split(',').map((s: string) => s.trim());
          }
        } else if (Array.isArray(req.body.target_labels)) {
          targetLabels = req.body.target_labels;
        }
      }

      const dataset = parseAndRegisterCsv(csvContent, {
        name: req.body.name || 'Custom Ingested Dataset',
        domain: req.body.domain || 'Custom Domain Analytics',
        description: req.body.description || 'Uploaded tabular dataset for explainability assurance.',
        target_col: req.body.target_col,
        target_labels: targetLabels
      });

      // Pre-train models on the uploaded dataset
      getOrTrainModel(dataset.id, 'xgboost');
      getOrTrainModel(dataset.id, 'random_forest');

      res.json({
        success: true,
        message: `Successfully ingested dataset '${dataset.name}' with ${dataset.total_records} rows and ${dataset.feature_names.length} features.`,
        dataset: {
          id: dataset.id,
          name: dataset.name,
          domain: dataset.domain,
          description: dataset.description,
          target_col: dataset.target_col,
          target_labels: dataset.target_labels,
          feature_names: dataset.feature_names,
          feature_display_names: dataset.feature_display_names,
          total_records: dataset.total_records,
          positive_class_ratio: dataset.positive_class_ratio
        }
      });
    } catch (err: any) {
      res.status(400).json({ error: err.message || 'Dataset upload failed' });
    }
  });

  // 3. Models
  api.get('/models/supported', (req: Request, res: Response) => {
    res.json({ models: SUPPORTED_MODELS });
  });

  api.get('/models/info', (req: Request, res: Response) => {
    try {
      const datasetId = (req.query.dataset_id as string) || 'credit_risk_v32';
      const modelType = (req.query.model_type as string) || 'xgboost';
      const info = getModelInfo(datasetId, modelType);
      res.json(info);
    } catch (err: any) {
      res.status(404).json({ error: err.message || 'Model info not found' });
    }
  });

  // 4. Instances
  api.get('/instances', (req: Request, res: Response) => {
    try {
      const datasetId = (req.query.dataset_id as string) || 'credit_risk_v32';
      const modelType = (req.query.model_type as string) || 'xgboost';
      const limit = Math.min(50, parseInt(req.query.limit as string) || 15);

      const dataset = getDatasetById(datasetId);
      if (!dataset) return res.status(404).json({ error: 'Dataset not found' });

      const model = getOrTrainModel(datasetId, modelType);
      const instances = dataset.X.slice(0, limit).map((vec, idx) => {
        const rowObj = dataset.raw_data[idx] || {};
        const probs = model.predict_proba(vec);
        const pred = probs[1] >= 0.5 ? 1 : 0;
        const targetLabel = dataset.target_labels[pred] || `Class ${pred}`;
        const actualLabel = dataset.target_labels[dataset.y[idx]] || `Class ${dataset.y[idx]}`;
        return {
          instance_id: rowObj.id || `INST-${1000 + idx}`,
          index: idx,
          features: vec,
          feature_dict: Object.fromEntries(dataset.feature_names.map((f, j) => [f, vec[j]])),
          actual_target: dataset.y[idx],
          actual_label: actualLabel,
          predicted_target: pred,
          predicted_label: targetLabel,
          prediction_label: targetLabel,
          prediction: pred,
          confidence: Number(Math.max(probs[0], probs[1]).toFixed(4)),
          probabilities: [Number(probs[0].toFixed(4)), Number(probs[1].toFixed(4))]
        };
      });

      res.json({ instances, total: dataset.X.length });
    } catch (err: any) {
      res.status(500).json({ error: err.message || 'Failed to fetch sample instances' });
    }
  });

  // 5. Explain Instance
  api.post('/explain', (req: Request, res: Response) => {
    try {
      const { dataset_id, model_type, instance_vector, explainer_type } = req.body;
      const result = generateExplanation(
        dataset_id || 'credit_risk_v32',
        model_type || 'xgboost',
        instance_vector,
        explainer_type || 'both'
      );
      res.json(result);
    } catch (err: any) {
      res.status(400).json({ error: err.message || 'Explanation computation failed' });
    }
  });

  // 6. Repository
  api.get('/repository/explanations', (req: Request, res: Response) => {
    try {
      const dataset_id = req.query.dataset_id as string;
      const model_type = req.query.model_type as string;
      const explainer_type = req.query.explainer_type as string;
      const limit = req.query.limit ? parseInt(req.query.limit as string) : 50;

      const result = queryExplanationRepository({ dataset_id, model_type, explainer_type, limit });
      res.json(result);
    } catch (err: any) {
      res.status(500).json({ error: err.message || 'Repository query failed' });
    }
  });

  // 7. Full Audit
  api.post('/audit/full', (req: Request, res: Response) => {
    try {
      const { dataset_id, model_type, lead_auditor } = req.body;
      const result = executeFullAudit({
        dataset_id: dataset_id || 'credit_risk_v32',
        model_type: model_type || 'xgboost',
        lead_auditor: lead_auditor || 'Lead AI Risk Officer'
      });
      res.json(result);
    } catch (err: any) {
      res.status(400).json({ error: err.message || 'Full audit failed' });
    }
  });

  // 8. Individual Dimension Audits
  api.post('/audit/stability', (req: Request, res: Response) => {
    try {
      const { dataset_id, model_type, epsilon, n_samples } = req.body;
      const result = runStabilityAuditEngine(dataset_id || 'credit_risk_v32', model_type || 'xgboost', epsilon || 0.02, n_samples || 15);
      res.json(result);
    } catch (err: any) {
      res.status(400).json({ error: err.message });
    }
  });

  api.post('/audit/fidelity', (req: Request, res: Response) => {
    try {
      const { dataset_id, model_type, n_samples } = req.body;
      const result = runFidelityAuditEngine(dataset_id || 'credit_risk_v32', model_type || 'xgboost', n_samples || 15);
      res.json(result);
    } catch (err: any) {
      res.status(400).json({ error: err.message });
    }
  });

  api.post('/audit/consistency', (req: Request, res: Response) => {
    try {
      const { dataset_id, model_type, top_k, n_samples } = req.body;
      const result = runConsistencyAuditEngine(dataset_id || 'credit_risk_v32', model_type || 'xgboost', top_k || 3, n_samples || 15);
      res.json(result);
    } catch (err: any) {
      res.status(400).json({ error: err.message });
    }
  });

  api.post('/audit/drift', (req: Request, res: Response) => {
    try {
      const { dataset_id, model_type, scenario, n_samples } = req.body;
      const result = runDriftAuditEngine(dataset_id || 'credit_risk_v32', model_type || 'xgboost', scenario || 'temporal_drift', n_samples || 20);
      res.json(result);
    } catch (err: any) {
      res.status(400).json({ error: err.message });
    }
  });

  api.post('/audit/manipulation', (req: Request, res: Response) => {
    try {
      const { dataset_id, model_type, n_samples } = req.body;
      const result = runManipulationAuditEngine(dataset_id || 'credit_risk_v32', model_type || 'xgboost', n_samples || 8);
      res.json(result);
    } catch (err: any) {
      res.status(400).json({ error: err.message });
    }
  });

  api.post('/audit/coverage', (req: Request, res: Response) => {
    try {
      const { dataset_id, model_type, n_samples } = req.body;
      const result = runCoverageAuditEngine(dataset_id || 'credit_risk_v32', model_type || 'xgboost', n_samples || 20);
      res.json(result);
    } catch (err: any) {
      res.status(400).json({ error: err.message });
    }
  });

  // 9. Governance Reports History & Detail
  api.get('/reports/history', (req: Request, res: Response) => {
    try {
      const history = getAuditReportsHistory();
      res.json({ history });
    } catch (err: any) {
      res.status(500).json({ error: err.message });
    }
  });

  api.get('/reports/:id', (req: Request, res: Response) => {
    try {
      const report = getAuditReportDetail(req.params.id);
      if (!report) return res.status(404).json({ error: 'Audit report not found' });
      res.json({ report });
    } catch (err: any) {
      res.status(500).json({ error: err.message });
    }
  });

  // Mount API router
  app.use('/api', api);

  // Vite middleware in dev or static files in prod
  if (process.env.NODE_ENV !== 'production') {
    const { createServer: createViteServer } = await import('vite');
    const vite = await createViteServer({
      server: { middlewareMode: true },
      appType: 'spa',
    });
    app.use(vite.middlewares);
  } else {
    const distPath = path.join(process.cwd(), 'dist');
    app.use(express.static(distPath));
    app.get('*', (req: Request, res: Response) => {
      res.sendFile(path.join(distPath, 'index.html'));
    });
  }

  app.listen(PORT, '0.0.0.0', () => {
    console.log(`Explainability Auditor Engine and UI running on http://0.0.0.0:${PORT}`);
  });
}

startServer();
