"""Tests for explainable risk scoring and priority classification."""

from __future__ import annotations

from agents.risk_agent import RiskAndPriorityAgent
from engine.scoring import classify_priority


def test_priority_classification_thresholds() -> None:
    assert classify_priority(80.0) == "CRITICAL"
    assert classify_priority(75.0) == "CRITICAL"
    assert classify_priority(60.0) == "HIGH"
    assert classify_priority(40.0) == "MEDIUM"
    assert classify_priority(20.0) == "LOW"


def test_risk_agent_returns_bounded_explainable_score() -> None:
    agent = RiskAndPriorityAgent()
    high_risk = agent.score_incident(
        disaster_type="Earthquake",
        assessed_severity=5.0,
        people_count=70,
        urgency="Immediate",
        road_accessibility="Blocked / Cut Off",
        nearest_facility_km=18.0,
    )
    assert 75.0 <= high_risk.risk_score <= 100.0
    assert high_risk.priority_category == "CRITICAL"
    assert len(high_risk.factor_breakdown) == 5
    assert "CRITICAL" in high_risk.explanation

    low_risk = agent.score_incident(
        disaster_type="Flood",
        assessed_severity=1.0,
        people_count=0,
        urgency="Low",
        road_accessibility="Clear",
        nearest_facility_km=2.0,
    )
    assert 0.0 <= low_risk.risk_score < 35.0
    assert low_risk.priority_category == "LOW"
