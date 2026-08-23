"""Risk classification and regulatory approval determination."""

from typing import Tuple

from xai_auditor.core.types import ApprovalStatus, RiskTier


def classify_risk(trust_score: int) -> Tuple[RiskTier, ApprovalStatus]:
    """
    Classify risk tier and regulatory approval status based on Trust Score:
    85 - 100: Low Risk -> Approved for Unconditional Production Deployment
    75 - 84:  Medium Risk -> Approved with Standard Governance Telemetry
    60 - 74:  High Risk -> Conditional Approval with Mandatory Secondary Review
     0 - 59:  Critical Risk -> Deployment Rejected / Hard Re-Audit Mandated
    """
    if trust_score >= 85:
        return (
            RiskTier.LOW_RISK,
            ApprovalStatus.APPROVED_UNCONDITIONAL,
        )
    elif trust_score >= 75:
        return (
            RiskTier.MEDIUM_RISK,
            ApprovalStatus.APPROVED_STANDARD_TELEMETRY,
        )
    elif trust_score >= 60:
        return (
            RiskTier.HIGH_RISK,
            ApprovalStatus.CONDITIONAL_APPROVAL,
        )
    else:
        return (
            RiskTier.CRITICAL_RISK,
            ApprovalStatus.REJECTED_REAUDIT_REQUIRED,
        )
