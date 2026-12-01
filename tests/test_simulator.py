"""Tests for the functional What-If Disaster Simulator."""

from __future__ import annotations

from agents.vision_agent import VisionAgent
from engine.coordinator import MultiAgentCoordinator
from engine.simulator import WhatIfParameters, WhatIfSimulator


def test_what_if_simulator_recalculates_scores_and_detects_shortages() -> None:
    coordinator = MultiAgentCoordinator(vision_agent=VisionAgent(model_loader=lambda _: (None, "offline")))
    incidents, teams, facilities, _ = coordinator.build_demo_state()
    simulator = WhatIfSimulator(coordinator=coordinator)

    params = WhatIfParameters(
        target_incident_id="ALL",
        severity_delta=1,
        additional_people=25,
        road_override="Blocked / Cut Off",
        urgency_override="Immediate",
        unavailable_team_ids=[teams[0]["team_id"]],
        reduce_available_teams_by=1,
    )

    sim_res = simulator.run_simulation(incidents, teams, facilities, params)
    summary = sim_res["summary"]

    assert summary["available_teams_after"] == summary["available_teams_before"] - 2
    assert summary["unassigned_after"] > summary["unassigned_before"]
    assert summary["avg_risk_after"] >= summary["avg_risk_before"]
    assert len(sim_res["shortage_warnings"]) >= 1
    assert len(sim_res["comparisons"]) == len(incidents)
    assert any(c["assignment_status_change"] == "LOST_COVERAGE" for c in sim_res["comparisons"])
