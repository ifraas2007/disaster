"""Agent 4: Explainable Risk and Priority Assessment Agent."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional

from engine.scoring import calculate_risk_breakdown


@dataclass
class RiskAssessmentResult:
    """Structured explainable risk score and priority result."""

    risk_score: float
    priority_category: str
    factor_breakdown: List[Dict[str, Any]]
    explanation: str


class RiskAndPriorityAgent:
    """Agent 4: Computes deterministic 0–100 emergency priority score with full reasoning."""

    def score_incident(
        self,
        disaster_type: str,
        assessed_severity: float,
        people_count: int,
        urgency: str,
        road_accessibility: str,
        nearest_facility_km: Optional[float] = None,
    ) -> RiskAssessmentResult:
        """Calculate score, priority category, factor contributions, and explanation."""
        breakdown = calculate_risk_breakdown(
            disaster_type=disaster_type,
            assessed_severity=assessed_severity,
            people_count=people_count,
            urgency=urgency,
            road_accessibility=road_accessibility,
            nearest_facility_km=nearest_facility_km,
        )

        score = breakdown["risk_score"]
        priority = breakdown["priority"]
        factors = breakdown["factors"]

        # Sort factors by relative contribution to explain top drivers clearly
        top_drivers = sorted(factors, key=lambda f: f["points"] / f["max_points"], reverse=True)[:3]
        driver_summary = "; ".join(
            f"{d['factor']} ({d['points']:.1f}/{d['max_points']:.0f} pts: {d['raw_value']})"
            for d in top_drivers
        )
        explanation = (
            f"Assigned [{priority}] priority with a score of {score:.1f}/100. "
            f"Primary drivers: {driver_summary}."
        )

        return RiskAssessmentResult(
            risk_score=score,
            priority_category=priority,
            factor_breakdown=factors,
            explanation=explanation,
        )
