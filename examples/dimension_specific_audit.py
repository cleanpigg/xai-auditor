"""Example running specific individual audit dimensions."""

import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "src")))

from xai_auditor import ConsistencyAuditor, StabilityAuditor
from xai_auditor.models.builtins import BuiltinRandomForest


def main() -> None:
    X = [
        [1.2, 0.4, 0.9],
        [0.3, 0.1, 0.2],
        [0.9, 0.7, 0.6],
        [0.2, 0.8, 0.4],
        [1.4, 0.3, 0.8],
        [0.5, 0.2, 0.1],
    ]
    y = [1, 0, 1, 0, 1, 0]
    names = ["feature_alpha", "feature_beta", "feature_gamma"]

    model = BuiltinRandomForest().fit(X, y)

    # 1. Run only Consistency Auditor (SHAP vs LIME with RBO)
    consistency_auditor = ConsistencyAuditor(top_k=2, rbo_p=0.85)
    res_cons = consistency_auditor.audit(model=model, X=X, feature_names=names)

    print(f"--- {res_cons.name} ---")
    print(f"Score:               {res_cons.score} / 100")
    print(f"Top-K Jaccard:       {res_cons.metrics['top_k_jaccard']}")
    print(f"Sign Agreement:      {res_cons.metrics['sign_agreement']}")
    print(f"Cosine Similarity:   {res_cons.metrics['cosine_similarity']}")
    print(f"Rank-Biased RBO:     {res_cons.metrics['rank_biased_overlap']}")

    # 2. Run only Stability Auditor
    stability_auditor = StabilityAuditor(epsilon=0.03)
    res_stab = stability_auditor.audit(model=model, X=X, feature_names=names)

    print(f"\n--- {res_stab.name} ---")
    print(f"Score:               {res_stab.score} / 100")
    print(f"Rank Correlation:    {res_stab.metrics['spearman_rank_correlation']}")
    print(f"Attribution Var:     {res_stab.metrics['attribution_variance']}")


if __name__ == "__main__":
    main()
