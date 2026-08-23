"""Dimension 6: Operational Coverage and Latency Profiling Auditor."""

import time
from typing import Any, Dict, List, Optional, Sequence

from xai_auditor.auditors.base import BaseAuditor
from xai_auditor.core.linalg import percentile
from xai_auditor.core.types import AuditDimension, ExplainerFamily
from xai_auditor.explainers.registry import create_explainer
from xai_auditor.models.base import BaseModelAdapter
from xai_auditor.results.models import DimensionResult, Finding
from xai_auditor.scoring.dimension_scores import score_operational_coverage


class CoverageAuditor(BaseAuditor):
    """
    Evaluates explainer generation success rates and measures tail SLA latency
    percentiles (p50, p95, p99) under simulated production request load.
    """

    def __init__(
        self,
        batch_size: int = 20,
        seed: int = 42,
    ) -> None:
        self.batch_size = batch_size
        self.seed = seed

    @property
    def dimension(self) -> AuditDimension:
        return AuditDimension.COVERAGE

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

        n_pts = min(len(X), self.batch_size)
        sample_X = [list(X[i]) for i in range(n_pts)]
        p = len(sample_X[0])

        names = (
            list(feature_names)
            if feature_names is not None
            else [f"feature_{j}" for j in range(p)]
        )

        explainer = create_explainer(
            ExplainerFamily.SHAP,
            model,
            background_data=sample_X,
            seed=self.seed,
        )

        latencies_ms: List[float] = []
        success_count = 0
        failure_count = 0

        for row in sample_X:
            t0 = time.perf_counter()
            try:
                exp = explainer.explain_instance(row, feature_names=names)
                # Verify non-trivial output
                if len(exp.attributions) == p and not any(map(lambda v: v != v, exp.attributions)):
                    success_count += 1
                else:
                    failure_count += 1
            except Exception:
                failure_count += 1
            t1 = time.perf_counter()
            latencies_ms.append((t1 - t0) * 1000.0)

        total_requests = success_count + failure_count
        success_rate = (success_count / total_requests * 100.0) if total_requests > 0 else 0.0

        p50 = percentile(latencies_ms, 50.0)
        p95 = percentile(latencies_ms, 95.0)
        p99 = percentile(latencies_ms, 99.0)
        mean_latency = sum(latencies_ms) / len(latencies_ms) if latencies_ms else 0.0

        # Compute dimension score
        score = score_operational_coverage(
            success_rate=success_rate,
            p95_latency_ms=p95,
        )

        # Generate findings
        findings: List[Finding] = []
        if success_rate >= 99.0 and p95 < 100.0:
            findings.append(
                Finding(
                    dimension=self.dimension,
                    severity="PASS",
                    title="Operational SLA Verification Passed",
                    description=(
                        f"Explanation generation achieved {success_rate:.1f}% success rate with "
                        f"p50 = {p50:.1f}ms and p95 tail latency = {p95:.1f}ms."
                    ),
                    recommendation="Meets standard online inference SLA bounds.",
                    metric_value=p95,
                )
            )
        else:
            findings.append(
                Finding(
                    dimension=self.dimension,
                    severity="MEDIUM",
                    title="Elevated Operational Latency or Generation Drop",
                    description=f"Tail latency p95 reached {p95:.1f}ms with success rate {success_rate:.1f}%.",
                    recommendation="Optimize explainer background size or consider asynchronous caching.",
                    metric_value=p95,
                )
            )

        elapsed_ms = (time.perf_counter() - start_time) * 1000.0

        return DimensionResult(
            dimension=self.dimension,
            name=self.name,
            score=score,
            weight=self.default_weight,
            metrics={
                "success_rate": round(success_rate, 2),
                "total_requests_tested": total_requests,
                "latency_p50_ms": round(p50, 2),
                "latency_p95_ms": round(p95, 2),
                "latency_p99_ms": round(p99, 2),
                "mean_latency_ms": round(mean_latency, 2),
            },
            findings=findings,
            raw_evidence={
                "latencies_ms": [round(l, 2) for l in latencies_ms[:10]],
            },
            execution_time_ms=round(elapsed_ms, 2),
        )
