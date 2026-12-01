"""Agent 2: Damage & Situation Assessment Agent (rule-assisted, uncertainty-aware)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import List

from config import SEVERITY_LEVELS
from utils.validators import sanitize_text

_HIGH_RISK_KEYWORDS = {
    "submerged": 0.45,
    "rooftop": 0.4,
    "trapped": 0.6,
    "collapsed": 0.55,
    "debris": 0.35,
    "surge": 0.4,
    "cut off": 0.45,
    "medical": 0.35,
    "triage": 0.4,
    "power outage": 0.25,
}


@dataclass
class DamageAssessmentResult:
    """Structured incident severity estimate with explicit uncertainty."""

    disaster_type: str
    reported_severity: int
    assessed_severity: float
    severity_label: str
    uncertainty_margin: float
    severity_range: str
    visual_evidence_used: bool
    field_indicators: List[str]
    explanation: str
    limitation_notice: str


class DamageAssessmentAgent:
    """Agent 2: Synthesizes disaster type, field reports, and visual counts.

    Explicitly avoids claiming validated structural engineering damage detection.
    """

    LIMITATION_NOTICE = (
        "Assessment Notice: Severity is estimated from field reports, road access, and "
        "visual people/vehicle counts. It is NOT a validated structural engineering damage inspection."
    )

    def assess(
        self,
        disaster_type: str,
        reported_severity: int,
        detected_people: int,
        detected_vehicles: int,
        road_accessibility: str,
        field_notes: str = "",
        vision_available: bool = True,
    ) -> DamageAssessmentResult:
        """Estimate effective severity and uncertainty margin with clear reasoning."""
        clean_notes = sanitize_text(field_notes, max_length=600).lower()
        base_sev = float(max(1, min(5, int(reported_severity))))
        adjustment = 0.0
        reasons: List[str] = [f"Baseline field-reported severity is {int(base_sev)}/5 ({SEVERITY_LEVELS[int(base_sev)]})."]
        matched_keywords: List[str] = []

        # Visual density corroboration
        if detected_people >= 40:
            adjustment += 0.35
            reasons.append(f"High crowd exposure ({detected_people} people) increases operational severity.")
        elif detected_people >= 15:
            adjustment += 0.15
            reasons.append(f"Moderate human presence ({detected_people} people) observed.")

        if detected_vehicles >= 8 and disaster_type in ("Flood", "Cyclone"):
            adjustment += 0.15
            reasons.append(f"{detected_vehicles} vehicles detected in {disaster_type.lower()} zone, indicating stranded transit risk.")

        # Road disruption impact
        if road_accessibility == "Blocked / Cut Off":
            adjustment += 0.35
            reasons.append("Primary road reported Blocked / Cut Off, elevating access severity.")
        elif road_accessibility == "Severely Restricted":
            adjustment += 0.2
            reasons.append("Severely restricted road access slows emergency ingress.")

        # Field note indicator scan
        kw_boost = 0.0
        for kw, weight in _HIGH_RISK_KEYWORDS.items():
            if kw in clean_notes:
                matched_keywords.append(kw)
                kw_boost += weight
        if matched_keywords:
            capped_boost = min(0.6, kw_boost)
            adjustment += capped_boost
            reasons.append(f"Field report mentions critical indicators: {', '.join(matched_keywords)}.")

        assessed = round(max(1.0, min(5.0, base_sev + adjustment)), 2)
        rounded_lvl = max(1, min(5, int(round(assessed))))

        # Uncertainty calculation: lower when vision + notes corroborate; higher if vision missing
        uncertainty = 0.45
        if not vision_available:
            uncertainty += 0.35
            reasons.append("Uncertainty widened because automated visual inference was unavailable.")
        if not clean_notes:
            uncertainty += 0.2
            reasons.append("Uncertainty widened because detailed field notes were not provided.")
        if abs(assessed - base_sev) >= 0.7:
            uncertainty += 0.15
        uncertainty = round(min(1.2, uncertainty), 2)

        low_bound = round(max(1.0, assessed - uncertainty), 2)
        high_bound = round(min(5.0, assessed + uncertainty), 2)

        return DamageAssessmentResult(
            disaster_type=disaster_type,
            reported_severity=int(base_sev),
            assessed_severity=assessed,
            severity_label=SEVERITY_LEVELS[rounded_lvl],
            uncertainty_margin=uncertainty,
            severity_range=f"{low_bound:.1f} – {high_bound:.1f} / 5.0",
            visual_evidence_used=vision_available,
            field_indicators=matched_keywords,
            explanation=" ".join(reasons),
            limitation_notice=self.LIMITATION_NOTICE,
        )
