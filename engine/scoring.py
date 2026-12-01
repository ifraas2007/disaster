"""Deterministic, explainable emergency risk scoring calculations."""

from __future__ import annotations

from typing import Any, Dict, List

from config import PRIORITY_THRESHOLDS

URGENCY_POINTS = {
    "Low": 4.0,
    "Moderate": 9.0,
    "High": 15.0,
    "Immediate": 20.0,
}

ROAD_ACCESS_POINTS = {
    "Clear": 2.0,
    "Partially Blocked": 7.0,
    "Severely Restricted": 11.0,
    "Blocked / Cut Off": 15.0,
}

DISASTER_ISOLATION_WEIGHT = {
    "Flood": 1.15,
    "Earthquake": 1.2,
    "Cyclone": 1.1,
}


def classify_priority(score: float) -> str:
    """Classify 0–100 risk score into priority category."""
    if score >= PRIORITY_THRESHOLDS["CRITICAL"]:
        return "CRITICAL"
    if score >= PRIORITY_THRESHOLDS["HIGH"]:
        return "HIGH"
    if score >= PRIORITY_THRESHOLDS["MEDIUM"]:
        return "MEDIUM"
    return "LOW"


def calculate_risk_breakdown(
    disaster_type: str,
    assessed_severity: float,
    people_count: int,
    urgency: str,
    road_accessibility: str,
    nearest_facility_km: float | None = None,
) -> Dict[str, Any]:
    """Compute explainable 0–100 risk score and individual factor contributions.

    Max weights:
    - Disaster Severity: 30.0
    - Affected People: 25.0
    - Reported Urgency: 20.0
    - Road Accessibility: 15.0
    - Location & Facility Accessibility: 10.0
    """
    clamped_sev = max(1.0, min(5.0, float(assessed_severity)))
    severity_pts = round(((clamped_sev - 1.0) / 4.0) * 24.0 + 6.0, 2)  # 6.0 .. 30.0

    clamped_people = max(0, int(people_count))
    if clamped_people == 0:
        people_pts = 0.0
    else:
        # Saturates smoothly toward 25 pts around 80+ people
        people_pts = round(min(25.0, 4.0 + (min(clamped_people, 80) / 80.0) * 21.0), 2)

    urgency_pts = round(URGENCY_POINTS.get(urgency, 9.0), 2)
    road_pts = round(ROAD_ACCESS_POINTS.get(road_accessibility, 7.0), 2)

    # Facility accessibility: closer than 2km => low penalty; >25km => high isolation
    dist_km = 8.0 if nearest_facility_km is None else max(0.0, float(nearest_facility_km))
    base_loc_pts = min(8.5, (dist_km / 25.0) * 8.5)
    multiplier = DISASTER_ISOLATION_WEIGHT.get(disaster_type, 1.0)
    location_pts = round(min(10.0, max(1.5, base_loc_pts * multiplier)), 2)

    total_score = round(
        min(100.0, max(0.0, severity_pts + people_pts + urgency_pts + road_pts + location_pts)),
        2,
    )
    priority = classify_priority(total_score)

    factors: List[Dict[str, Any]] = [
        {
            "factor": "Disaster Severity",
            "raw_value": f"{clamped_sev:.2f} / 5.0 ({disaster_type})",
            "points": severity_pts,
            "max_points": 30.0,
            "share_pct": round((severity_pts / 30.0) * 100.0, 1),
        },
        {
            "factor": "Affected / Detected People",
            "raw_value": f"{clamped_people} people",
            "points": people_pts,
            "max_points": 25.0,
            "share_pct": round((people_pts / 25.0) * 100.0, 1),
        },
        {
            "factor": "Reported Urgency",
            "raw_value": urgency,
            "points": urgency_pts,
            "max_points": 20.0,
            "share_pct": round((urgency_pts / 20.0) * 100.0, 1),
        },
        {
            "factor": "Road Accessibility",
            "raw_value": road_accessibility,
            "points": road_pts,
            "max_points": 15.0,
            "share_pct": round((road_pts / 15.0) * 100.0, 1),
        },
        {
            "factor": "Location & Facility Access",
            "raw_value": f"{dist_km:.1f} km to nearest facility" if nearest_facility_km is not None else "Distance unknown (default 8.0 km)",
            "points": location_pts,
            "max_points": 10.0,
            "share_pct": round((location_pts / 10.0) * 100.0, 1),
        },
    ]

    return {
        "risk_score": total_score,
        "priority": priority,
        "factors": factors,
    }
