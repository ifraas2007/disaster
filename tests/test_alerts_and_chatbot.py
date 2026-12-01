"""Tests for the Emergency Alert Engine and Offline Command Chatbot."""

from __future__ import annotations

from agents.chatbot_agent import RESQChatbotAgent
from agents.vision_agent import VisionAgent
from engine.alerts import AlertEngine
from engine.coordinator import MultiAgentCoordinator
from engine.simulator import WhatIfParameters, WhatIfSimulator


def test_alert_engine_triggers_critical_shortage_and_acknowledgement() -> None:
    coordinator = MultiAgentCoordinator(vision_agent=VisionAgent(model_loader=lambda _: (None, "offline")))
    incidents, teams, facilities, _ = coordinator.build_demo_state()

    # Run a harsh What-If so at least one high/critical incident loses team coverage
    sim = WhatIfSimulator(coordinator=coordinator).run_simulation(
        incidents,
        teams,
        facilities,
        WhatIfParameters(severity_delta=1, road_override="Blocked / Cut Off", reduce_available_teams_by=2),
    )

    engine = AlertEngine()
    alerts = engine.evaluate_alerts(
        incidents=sim["simulated_incidents"],
        simulation_result=sim,
    )
    assert any(a.severity == "CRITICAL" for a in alerts)
    assert any(a.category == "RESOURCE_SHORTAGE" for a in alerts)
    assert any(a.category == "WHAT_IF_ESCALATION" for a in alerts)

    first_id = alerts[0].alert_id
    ack_alerts = engine.evaluate_alerts(
        incidents=sim["simulated_incidents"],
        simulation_result=sim,
        acknowledged_ids={first_id},
    )
    toggled = next(a for a in ack_alerts if a.alert_id == first_id)
    assert toggled.acknowledged is True

    manual = engine.create_manual_alert("INC-2026-001", "WARNING", "Test", "Test msg", "Test act", counter=1)
    assert manual.alert_id == "ALT-MANUAL-001"
    csv_bytes = engine.export_alerts_csv([manual])
    assert b"ALT-MANUAL-001" in csv_bytes


def test_chatbot_answers_from_live_state_without_llm() -> None:
    coordinator = MultiAgentCoordinator(vision_agent=VisionAgent(model_loader=lambda _: (None, "offline")))
    incidents, teams, _, _ = coordinator.build_demo_state()
    alerts = AlertEngine().evaluate_alerts(incidents)
    bot = RESQChatbotAgent()

    top_ans = bot.answer("What is the highest priority incident right now?", incidents, teams, alerts)
    assert "INC-" in top_ans
    assert "/100" in top_ans

    inc_ans = bot.answer("Tell me about INC-2026-002", incidents, teams, alerts)
    assert "INC-2026-002" in inc_ans
    assert "Earthquake" in inc_ans

    alert_ans = bot.answer("Summarize active alerts", incidents, teams, alerts)
    assert "Alert Status" in alert_ans or "active" in alert_ans.lower()

    navic_ans = bot.answer("Explain NavIC and Vision limitations", incidents, teams, alerts)
    assert "SIMULATED_NAVIC" in navic_ans
    assert "structural building damage" in navic_ans.lower()
