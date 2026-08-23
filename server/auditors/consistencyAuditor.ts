import { ConsistencyResult } from '../../src/types';
import { getDatasetById } from '../data/datasets';
import { getOrTrainModel } from '../models/modelEngine';
import { computeShapValues, computeLimeValues } from '../xai/xaiEngine';

export function runConsistencyAuditEngine(
  datasetId: string,
  modelType: string,
  topK = 3,
  nSamples = 15
): ConsistencyResult {
  const dataset = getDatasetById(datasetId);
  if (!dataset) throw new Error(`Dataset '${datasetId}' not found.`);
  const model = getOrTrainModel(datasetId, modelType);

  const featureNames = dataset.feature_names;
  const instances = dataset.X.slice(0, Math.min(nSamples, dataset.X.length));

  const instance_comparisons: ConsistencyResult['instance_comparisons'] = [];
  const featureConsensusCount: Record<string, { agree: number; total: number }> = {};
  featureNames.forEach(f => { featureConsensusCount[f] = { agree: 0, total: 0 }; });

  let totalJaccard = 0;
  let totalRankCorr = 0;
  let totalSignAgree = 0;
  let totalCosineSim = 0;

  instances.forEach((inst, idx) => {
    const shap = computeShapValues(model, inst, dataset.X, featureNames).attributions;
    const lime = computeLimeValues(model, inst, dataset.feature_stds, featureNames);

    const shapSorted = Object.entries(shap).sort((a, b) => Math.abs(b[1]) - Math.abs(a[1]));
    const limeSorted = Object.entries(lime).sort((a, b) => Math.abs(b[1]) - Math.abs(a[1]));

    const topShap = shapSorted.slice(0, topK).map(e => e[0]);
    const topLime = limeSorted.slice(0, topK).map(e => e[0]);

    // Jaccard similarity of top-K features
    const intersection = topShap.filter(f => topLime.includes(f));
    const union = Array.from(new Set([...topShap, ...topLime]));
    const jaccard = intersection.length / Math.max(1, union.length);
    totalJaccard += jaccard;

    // Track per-feature agreement
    topShap.forEach(f => {
      featureConsensusCount[f].total++;
      if (topLime.includes(f)) {
        featureConsensusCount[f].agree++;
      }
    });

    // Spearman rank correlation
    const shapRanks = getRanks(featureNames.map(f => shap[f] || 0));
    const limeRanks = getRanks(featureNames.map(f => lime[f] || 0));
    const rankCorr = computeSpearman(shapRanks, limeRanks);
    totalRankCorr += rankCorr;

    // Sign agreement
    let signMatches = 0;
    featureNames.forEach(f => {
      const sSign = (shap[f] || 0) >= 0 ? 1 : -1;
      const lSign = (lime[f] || 0) >= 0 ? 1 : -1;
      if (sSign === lSign) signMatches++;
    });
    const signAgr = signMatches / featureNames.length;
    totalSignAgree += signAgr;

    // Cosine similarity
    let dot = 0, normS = 0, normL = 0;
    featureNames.forEach(f => {
      const s = shap[f] || 0;
      const l = lime[f] || 0;
      dot += s * l;
      normS += s * s;
      normL += l * l;
    });
    const cosine = dot / (Math.sqrt(normS) * Math.sqrt(normL) + 1e-6);
    totalCosineSim += Math.max(-1, Math.min(1, cosine));

    if (idx < 5) {
      instance_comparisons.push({
        instance_id: 1000 + idx,
        top_k_shap: topShap,
        top_k_lime: topLime,
        top_k_jaccard: Number(jaccard.toFixed(3)),
        rank_correlation: Number(rankCorr.toFixed(3)),
        sign_agreement: Number(signAgr.toFixed(3)),
        cosine_similarity: Number(cosine.toFixed(3)),
        shap_attributions: shap,
        lime_attributions: lime
      });
    }
  });

  const avgJaccard = totalJaccard / instances.length;
  const avgRankCorr = totalRankCorr / instances.length;
  const avgSignAgree = totalSignAgree / instances.length;
  const avgCosine = totalCosineSim / instances.length;

  const feature_agreement_analysis: ConsistencyResult['feature_agreement_analysis'] = featureNames.map(f => {
    const data = featureConsensusCount[f];
    const rate = data.total > 0 ? data.agree / data.total : 0.75;
    return {
      feature: f,
      agreement_rate: Number(rate.toFixed(2)),
      status: rate >= 0.70 ? 'Consensus' : rate >= 0.40 ? 'Moderate Divergence' : 'High Conflict'
    };
  });

  const consistencyScore = Math.max(30, Math.min(95, Math.round(avgJaccard * 40 + avgSignAgree * 35 + avgCosine * 25)));

  return {
    dimension: 'Consistency',
    score: consistencyScore,
    comparison: 'SHAP (Cooperative Game) vs LIME (Sparse Surrogate)',
    metrics: {
      top_k_feature_overlap: Number(avgJaccard.toFixed(3)),
      rank_correlation: Number(avgRankCorr.toFixed(3)),
      sign_agreement: Number(avgSignAgree.toFixed(3)),
      attribution_similarity: Number(avgCosine.toFixed(3)),
      consistency_score: consistencyScore
    },
    parameters: {
      top_k: topK,
      tested_instances: instances.length,
      methods: ['SHAP (Shapley)', 'LIME (Local Surrogate)']
    },
    feature_agreement_analysis,
    instance_comparisons,
    finding: consistencyScore >= 70
      ? `High cross-method alignment (Top-${topK} Jaccard ${(avgJaccard * 100).toFixed(1)}%). Core drivers remain consistent across explainer families.`
      : `Moderate cross-method divergence observed (Top-${topK} Jaccard ${(avgJaccard * 100).toFixed(1)}%). Secondary drivers show differing rank priorities.`
  };
}

function getRanks(arr: number[]): number[] {
  const sorted = arr.map((v, i) => ({ v, i })).sort((a, b) => b.v - a.v);
  const ranks = new Array(arr.length);
  sorted.forEach((item, r) => {
    ranks[item.i] = r + 1;
  });
  return ranks;
}

function computeSpearman(r1: number[], r2: number[]): number {
  const n = r1.length;
  if (n <= 1) return 1.0;
  let dSq = 0;
  for (let i = 0; i < n; i++) {
    const diff = r1[i] - r2[i];
    dSq += diff * diff;
  }
  return Math.max(-1, Math.min(1, 1 - (6 * dSq) / (n * (n * n - 1))));
}
