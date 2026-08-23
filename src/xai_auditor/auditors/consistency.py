"""Dimension 3: Cross-Method Explainer Consistency Auditor (SHAP vs LIME)."""

import time
from typing import Any, Dict, List, Optional, Sequence

from xai_auditor.auditors.base import BaseAuditor
from xai_auditor.core.linalg import cosine_similarity, mean
from xai_auditor.core.types import AuditDimension, ExplainerFamily
from xai_auditor.explainers.registry import create_explainer
from xai_auditor.metrics.correlation import spearman_rank_correlation
from xai_auditor.metrics.ranking import rank_biased_overlap, top_k_jaccard_similarity
from xai_auditor.metrics.similarity import sign_agreement_ratio
from xai_auditor.models.base import BaseModelAdapter
from xai_auditor.results.models import DimensionResult, Finding
from xai_auditor.scoring.dimension_scores import score_consistency


class ConsistencyAuditor(BaseAuditor):
    """
    Evaluates multi-explainer agreement between cooperative game-theoretic SHAP
    and local sparse linear LIME surrogates across Top-K overlap, sign agreement,
    cosine similarity, Spearman correlation, and Rank-Biased Overlap (RBO).
    """

    def __init__(
        self,
        top_k: int = 3,
        rbo_p: float = 0.9,
        n_samples: int = 15,
        seed: int = 42,
    ) -> None:
        self.top_k = top_k
        self.rbo_p = rbo_p
        self.n_samples = n_samples
        self.seed = seed

    @property
    def dimension(self) -> AuditDimension:
        return AuditDimension.CONSISTENCY

    def audit(
        self,
        model: BaseModelAdapter,
        X: Sequence[Sequence[float]],
        feature_names: Optional[Sequence[str]] = None,
        feature_stds: Optional[Sequence[float]] = None,
        feature_means: Optional[Sequence[float]] = None,
        **kwargs: Any,
    ) -> DimensionResult:
        start_time = time.perf_counter()

        n_pts = min(len(X), self.n_samples)
        sample_X = [list(X[i]) for i in range(n_pts)]
        p = len(sample_X[0])

        stds = list(feature_stds) if feature_stds else [1.0] * p
        names = (
            list(feature_names)
            if feature_names is not None
            else [f"feature_{j}" for j in range(p)]
        )

        # 1. Instantiate SHAP and LIME explainers
        shap_explainer = create_explainer(
            ExplainerFamily.SHAP,
            model,
            background_data=sample_X,
            seed=self.seed,
        )
        lime_explainer = create_explainer(
            ExplainerFamily.LIME,
            model,
            feature_stds=stds,
            seed=self.seed,
        )

        jaccard_list: List[float] = []
        sign_agreement_list: List[float] = []
        cosine_sim_list: List[float] = []
        spearman_list: List[float] = []
        rbo_list: List[float] = []

        for i in range(n_pts):
            row = sample_X[i]
            exp_shap = shap_explainer.explain_instance(row, feature_names=names)
            exp_lime = lime_explainer.explain_instance(row, feature_names=names)

            # Top-K feature names
            top_shap = exp_shap.get_top_k_features(k=self.top_k)
            top_lime = exp_lime.get_top_k_features(k=self.top_k)

            # All ranked feature names (for RBO and full ranking)
            all_ranked_shap = exp_shap.get_top_k_features(k=p)
            all_ranked_lime = exp_lime.get_top_k_features(k=p)

            # 1. Top-K Jaccard
            j_k = top_k_jaccard_similarity(top_shap, top_lime, k=self.top_k)
            jaccard_list.append(j_k)

            # 2. Sign Agreement
            sign_agr = sign_agreement_ratio(exp_shap.attributions, exp_lime.attributions)
            sign_agreement_list.append(sign_agr)

            # 3. Cosine Similarity
            cos_val = cosine_similarity(exp_shap.attributions, exp_lime.attributions)
            cosine_sim_list.append(cos_val)

            # 4. Spearman Rank Correlation
            sp_corr = spearman_rank_correlation(exp_shap.attributions, exp_lime.attributions)
            spearman_list.append(sp_corr)

            # 5. Rank-Biased Overlap (RBO)
            rbo_val = rank_biased_overlap(all_ranked_shap, all_ranked_lime, p=self.rbo_p, k=p)
            rbo_list.append(rbo_val)

        avg_jaccard = mean(jaccard_list)
        avg_sign_agr = mean(sign_agreement_list)
        avg_cosine = mean(cosine_sim_list)
        avg_spearman = mean(spearman_list)
        avg_rbo = mean(rbo_list)

        # Compute dimension score
        score = score_consistency(
            top_k_jaccard=avg_jaccard,
            sign_agreement=avg_sign_agr,
            cosine_sim=avg_cosine,
            rbo=avg_rbo,
        )

        # Generate findings
        findings: List[Finding] = []
        if score >= 75:
            findings.append(
                Finding(
                    dimension=self.dimension,
                    severity="PASS",
                    title="Strong Multi-Explainer Consensus (SHAP vs LIME)",
                    description=(
                        f"SHAP and LIME exhibited high consensus with {avg_jaccard*100:.1f}% Top-{self.top_k} "
                        f"Jaccard overlap, {avg_sign_agr*100:.1f}% sign agreement, and RBO of {avg_rbo:.3f}."
                    ),
                    recommendation="Explanations are robust across differing surrogate philosophies.",
                    metric_value=avg_rbo,
                )
            )
        else:
            findings.append(
                Finding(
                    dimension=self.dimension,
                    severity="MEDIUM",
                    title="Cross-Method Attribution Disagreement Detected",
                    description=(
                        f"SHAP and LIME disagree on top drivers (Jaccard: {avg_jaccard:.2f}, "
                        f"Sign Agreement: {avg_sign_agr:.2f}, RBO: {avg_rbo:.2f})."
                    ),
                    recommendation="Investigate non-linear feature interactions that cause LIME linear surrogates to diverge.",
                    metric_value=avg_rbo,
                )
            )

        elapsed_ms = (time.perf_counter() - start_time) * 1000.0

        return DimensionResult(
            dimension=self.dimension,
            name=self.name,
            score=score,
            weight=self.default_weight,
            metrics={
                "top_k_jaccard": round(avg_jaccard, 4),
                "sign_agreement": round(avg_sign_agr, 4),
                "cosine_similarity": round(avg_cosine, 4),
                "spearman_rank_correlation": round(avg_spearman, 4),
                "rank_biased_overlap": round(avg_rbo, 4),
                "top_k_tested": self.top_k,
                "rbo_p_parameter": self.rbo_p,
                "n_samples_tested": n_pts,
            },
            findings=findings,
            raw_evidence={
                "jaccard_scores": [round(j, 3) for j in jaccard_list[:5]],
                "rbo_scores": [round(r, 3) for r in rbo_list[:5]],
            },
            execution_time_ms=round(elapsed_ms, 2),
        )
