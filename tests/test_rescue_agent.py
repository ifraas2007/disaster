"""Tests for RescueCoordinationAgent allocation and duplicate prevention."""

from __future__ import annotations

from agents.rescue_agent import RescueCoordinationAgent


def test_rescue_allocation_priority_and_no_duplicate_assignment() -> None:
    agent = RescueCoordinationAgent()
    incidents = [
        {
            "incident_id": "INC-LOW",
            "disaster_type": "Flood",
            "priority": "MEDIUM",
            "risk_score": 45.0,
            "severity": 2,
            "detected_people": 10,
            "road_accessibility": "Clear",
            "coordinates": {"latitude": 26.1, "longitude": 91.7},
        },
        {
            "incident_id": "INC-TOP",
            "disaster_type": "Flood",
            "priority": "CRITICAL",
            "risk_score": 92.0,
            "severity": 5,
            "detected_people": 60,
            "road_accessibility": "Blocked / Cut Off",
            "coordinates": {"latitude": 26.2, "longitude": 91.8},
        },
        {
            "incident_id": "INC-MID",
            "disaster_type": "Cyclone",
            "priority": "HIGH",
            "risk_score": 70.0,
            "severity": 4,
            "detected_people": 25,
            "road_accessibility": "Partially Blocked",
            "coordinates": {"latitude": 19.8, "longitude": 85.8},
        },
    ]
    teams = [
        {
            "team_id": "TEAM-1",
            "name": "Boat Rescue 1",
            "specialty": "Flood",
            "capabilities": ["Flood", "Cyclone"],
            "capacity_people": 65,
            "available": True,
            "latitude": 26.15,
            "longitude": 91.75,
        },
        {
            "team_id": "TEAM-2",
            "name": "Cyclone Unit 2",
            "specialty": "Cyclone",
            "capabilities": ["Cyclone"],
            "capacity_people": 40,
            "available": True,
            "latitude": 19.85,
            "longitude": 85.82,
        },
    ]

    result = agent.allocate_teams(incidents, teams)
    assert result.assigned_count == 2
    assert result.unassigned_count == 1

    alloc_map = {a["incident_id"]: a for a in result.allocations}
    assert alloc_map["INC-TOP"]["team_id"] == "TEAM-1"
    assert alloc_map["INC-MID"]["team_id"] == "TEAM-2"
    assert alloc_map["INC-LOW"]["status"] == "UNASSIGNED"

    assigned_ids = [a["team_id"] for a in result.allocations if a["team_id"] is not None]
    assert len(assigned_ids) == len(set(assigned_ids))
