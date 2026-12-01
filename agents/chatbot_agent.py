"""Offline, deterministic, grounded Command Chatbot Agent for RESQ-X.

Answers operator queries strictly from live platform state (incidents, 5-agent
outputs, rescue teams, active alerts, and What-If simulation results) without
using paid APIs or paid LLM services.
"""

from __future__ import annotations

import re
from typing import Any, Dict, List, Optional

from engine.alerts import AlertRecord
from utils.validators import sanitize_text


class RESQChatbotAgent:
    """Grounded operational assistant using deterministic intent matching and live state."""

    SUGGESTED_PROMPTS = [
        "What is the highest priority incident right now?",
        "Which incidents are unassigned or short on teams?",
        "Summarize active emergency alerts",
        "List rescue team status and assignments",
        "What changed in the What-If simulation?",
        "Explain NavIC and Vision Agent limitations",
    ]

    def answer(
        self,
        user_query: str,
        incidents: List[Dict[str, Any]],
        rescue_teams: List[Dict[str, Any]],
        alerts: List[AlertRecord],
        simulation_result: Optional[Dict[str, Any]] = None,
    ) -> str:
        """Generate a factual, state-grounded response to an operator question."""
        query = sanitize_text(user_query, max_length=400)
        if not query:
            return "Please enter a question about incidents, alerts, rescue teams, NavIC coordinates, or the What-If simulation."

        q_lower = query.lower()

        # 1. Check if the user asked about a specific Incident ID (e.g. INC-2026-002 or INC-USER-006)
        id_match = re.search(r"\b(INC-[A-Z0-9-]+)\b", query.upper())
        if id_match:
            target_id = id_match.group(1)
            return self._explain_incident(target_id, incidents)

        # 2. Highest priority / top risk / worst incident
        if any(k in q_lower for k in ("highest", "top priority", "most critical", "worst", "urgent", "priority")):
            if "how" in q_lower and ("score" in q_lower or "calculat" in q_lower):
                return self._explain_scoring_method()
            return self._summarize_top_incidents(incidents)

        # 3. Active alerts
        if any(k in q_lower for k in ("alert", "warning", "siren", "notification")):
            return self._summarize_alerts(alerts)

        # 4. Unassigned / shortage / gap
        if any(k in q_lower for k in ("unassigned", "shortage", "gap", "without team", "no team", "missing team")):
            return self._summarize_unassigned(incidents)

        # 5. Rescue teams status
        if any(k in q_lower for k in ("team", "ndrf", "usar", "rescue unit", "assigned", "allocation", "dispatch")):
            return self._summarize_teams(incidents, rescue_teams)

        # 6. What-If simulation
        if any(k in q_lower for k in ("what-if", "what if", "simulat", "before and after", "stress")):
            return self._summarize_simulation(simulation_result)

        # 7. NavIC / Vision limitations / AI / capabilities / help
        if any(k in q_lower for k in ("navic", "satellite", "gps", "yolo", "vision", "damage", "limitation", "accuracy")):
            return self._explain_architecture_honesty()

        # 8. Disaster-type filter queries (Flood / Earthquake / Cyclone)
        for dtype in ("flood", "earthquake", "cyclone"):
            if dtype in q_lower:
                return self._summarize_by_disaster(dtype.capitalize(), incidents)

        # 9. General status / overview / greeting
        if any(k in q_lower for k in ("hello", "hi", "help", "status", "summary", "overview", "situation")):
            return self._overall_situation_brief(incidents, rescue_teams, alerts)

        # Fallback grounded response listing supported queries + quick overview
        return (
            f"I operate completely offline using live RESQ-X state (no external LLM). Here is a quick snapshot:\n\n"
            f"{self._overall_situation_brief(incidents, rescue_teams, alerts)}\n\n"
            "You can ask me about a specific Incident ID (like `INC-2026-002`), **highest priority incident**, "
            "**unassigned incidents**, **active alerts**, **rescue teams**, **What-If simulation results**, "
            "or **Flood / Earthquake / Cyclone** status."
        )

    @staticmethod
    def _explain_incident(incident_id: str, incidents: List[Dict[str, Any]]) -> str:
        inc = next((i for i in incidents if i["incident_id"].upper() == incident_id), None)
        if not inc:
            available = ", ".join(i["incident_id"] for i in incidents) or "None"
            return f"Incident `{incident_id}` was not found in the current session. Available IDs: `{available}`."

        outputs = inc.get("agent_outputs", {})
        dmg = outputs.get("damage", {})
        nav = outputs.get("navic", {})
        risk = outputs.get("risk", {})
        coords = inc.get("coordinates", {})

        return (
            f"### Incident Brief: `{inc['incident_id']}` [{inc['priority']}]\n"
            f"- **Title / Label:** {inc['title']} (`{inc.get('data_source_label', 'SIMULATED')}`)\n"
            f"- **Disaster & Severity:** {inc['disaster_type']} | Reported `{inc['severity']}/5`, Assessed `{dmg.get('assessed_severity', inc['severity'])}/5` (Range `{dmg.get('severity_range', 'N/A')}`)\n"
            f"- **People Detected/Reported:** {inc['detected_people']} | **Road Access:** {inc['road_accessibility']}\n"
            f"- **NavIC / Location:** Lat `{coords.get('latitude')}`, Lon `{coords.get('longitude')}` | Source: `{inc['positioning_source']}` | Nearest Simulated Facility: {nav.get('nearest_facility_name')} ({nav.get('nearest_facility_km')} km)\n"
            f"- **Risk Score:** `{inc['risk_score']:.1f}/100` — {risk.get('explanation', '')}\n"
            f"- **Assigned Team:** {inc.get('assigned_rescue_team') or 'UNASSIGNED'}\n"
            f"- **Recommended Response:** {inc.get('recommended_response', '')}"
        )

    @staticmethod
    def _summarize_top_incidents(incidents: List[Dict[str, Any]]) -> str:
        if not incidents:
            return "No incidents are currently registered."
        ordered = sorted(incidents, key=lambda x: -float(x.get("risk_score", 0.0)))
        top = ordered[0]
        lines = [
            f"**Highest Priority Incident:** `{top['incident_id']}` [{top['priority']}] — **{top['risk_score']:.1f}/100** ({top['disaster_type']})",
            f"- **Location:** {top['title']}",
            f"- **Why:** {top.get('agent_outputs', {}).get('risk', {}).get('explanation', '')}",
            f"- **Assigned Team:** {top.get('assigned_rescue_team') or 'UNASSIGNED'}",
            "",
            "**Top Ranked Queue:**",
        ]
        for idx, item in enumerate(ordered[:5], start=1):
            team_txt = item.get("assigned_rescue_team") or "UNASSIGNED"
            lines.append(
                f"{idx}. `{item['incident_id']}` [{item['priority']}] — {item['risk_score']:.1f}/100 | "
                f"{item['disaster_type']} | People: {item['detected_people']} | Team: {team_txt}"
            )
        return "\n".join(lines)

    @staticmethod
    def _summarize_alerts(alerts: List[AlertRecord]) -> str:
        if not alerts:
            return "There are currently **0 active alerts**."
        unack = [a for a in alerts if not a.acknowledged]
        crit = sum(1 for a in unack if a.severity == "CRITICAL")
        warn = sum(1 for a in unack if a.severity == "WARNING")
        lines = [
            f"**Alert Status:** {len(unack)} active unacknowledged alert(s) (`{crit}` CRITICAL, `{warn}` WARNING) out of {len(alerts)} total.",
            "",
        ]
        for a in unack[:6]:
            lines.append(f"- **[{a.severity}] {a.alert_id}**: {a.message} *(Action: {a.recommended_action})*")
        if not unack:
            lines.append("All generated alerts have been acknowledged by the operator.")
        return "\n".join(lines)

    @staticmethod
    def _summarize_unassigned(incidents: List[Dict[str, Any]]) -> str:
        unassigned = [i for i in incidents if not i.get("assigned_rescue_team")]
        if not unassigned:
            return "All current incidents have an assigned rescue team."
        lines = [f"**Unassigned Incidents ({len(unassigned)}):**"]
        for inc in sorted(unassigned, key=lambda x: -float(x["risk_score"])):
            reason = inc.get("agent_outputs", {}).get("rescue", {}).get("reason", "Insufficient available teams.")
            lines.append(
                f"- `{inc['incident_id']}` [{inc['priority']}] ({inc['disaster_type']}, {inc['risk_score']:.1f}/100) — {reason}"
            )
        return "\n".join(lines)

    @staticmethod
    def _summarize_teams(incidents: List[Dict[str, Any]], rescue_teams: List[Dict[str, Any]]) -> str:
        assign_by_team: Dict[str, str] = {}
        for inc in incidents:
            tid = inc.get("assigned_team_id")
            if tid:
                assign_by_team[tid] = f"{inc['incident_id']} [{inc['priority']}]"

        lines = [f"**Rescue Teams Overview ({len(rescue_teams)} total, SIMULATED):**"]
        for t in rescue_teams:
            if not t.get("available", True):
                status = "UNAVAILABLE"
            elif t["team_id"] in assign_by_team:
                status = f"ASSIGNED to `{assign_by_team[t['team_id']]}`"
            else:
                status = "AVAILABLE (Standby)"
            lines.append(
                f"- `{t['team_id']}` ({t['specialty']}, cap {t.get('capacity_people')}): **{status}**"
            )
        return "\n".join(lines)

    @staticmethod
    def _summarize_simulation(simulation_result: Optional[Dict[str, Any]]) -> str:
        if not simulation_result:
            return (
                "No What-If simulation has been run yet in this session. Open **6. What-If Simulator**, "
                "adjust severity, road blocks, or team availability, and click **Run What-If Simulation**."
            )
        s = simulation_result["summary"]
        warns = simulation_result.get("shortage_warnings", [])
        lines = [
            "**Latest What-If Simulation Summary (`SIMULATED_WHAT_IF`):**",
            f"- **Available Teams:** {s['available_teams_before']} -> {s['available_teams_after']}",
            f"- **Unassigned Incidents:** {s['unassigned_before']} -> {s['unassigned_after']}",
            f"- **Average Risk Score:** {s['avg_risk_before']:.1f} -> {s['avg_risk_after']:.1f} (`{s['avg_risk_delta']:+.1f}` pts)",
            f"- **Priority Shifts:** {s['priority_changes_count']} incident(s)",
        ]
        if s["newly_unassigned_ids"]:
            lines.append(f"- **Newly Unassigned (Lost Coverage):** {', '.join(s['newly_unassigned_ids'])}")
        if warns:
            lines.append("- **Shortage Warnings:** " + " | ".join(warns[:3]))
        return "\n".join(lines)

    @staticmethod
    def _summarize_by_disaster(disaster_type: str, incidents: List[Dict[str, Any]]) -> str:
        subset = [i for i in incidents if i["disaster_type"].lower() == disaster_type.lower()]
        if not subset:
            return f"There are currently no `{disaster_type}` incidents registered."
        lines = [f"**{disaster_type} Incidents ({len(subset)}):**"]
        for inc in sorted(subset, key=lambda x: -float(x["risk_score"])):
            lines.append(
                f"- `{inc['incident_id']}` [{inc['priority']}] — {inc['risk_score']:.1f}/100 | "
                f"Road: {inc['road_accessibility']} | Team: {inc.get('assigned_rescue_team') or 'UNASSIGNED'}"
            )
        return "\n".join(lines)

    @staticmethod
    def _explain_scoring_method() -> str:
        return (
            "**Explainable Risk Score Formula (0–100):**\n"
            "1. **Disaster Severity** (up to `30` pts) — from Damage Assessment Agent (`1.0–5.0`)\n"
            "2. **Affected / Detected People** (up to `25` pts)\n"
            "3. **Reported Urgency** (up to `20` pts: Low `4`, Moderate `9`, High `15`, Immediate `20`)\n"
            "4. **Road Accessibility** (up to `15` pts: Clear `2` up to Blocked/Cut Off `15`)\n"
            "5. **Location & Facility Access** (up to `10` pts based on distance to nearest facility)\n\n"
            "Thresholds: `CRITICAL >= 75`, `HIGH >= 55`, `MEDIUM >= 35`, `LOW < 35`."
        )

    @staticmethod
    def _explain_architecture_honesty() -> str:
        return (
            "**RESQ-X Technical Scope & Guardrails:**\n"
            "- **NavIC Location Intelligence:** Software-only hackathon build. Demo coordinates are clearly labelled `SIMULATED_NAVIC`, while the JSON Receiver Interface accepts external receiver payloads without fabricating satellite counts or accuracy.\n"
            "- **AI Vision Agent (YOLOv8n):** Detects people and vehicles (`car`, `bus`, `truck`, `motorcycle`, `bicycle`) in 2D images. It does **not** detect structural building damage or exact object GPS coordinates inside an image."
        )

    @staticmethod
    def _overall_situation_brief(
        incidents: List[Dict[str, Any]],
        rescue_teams: List[Dict[str, Any]],
        alerts: List[AlertRecord],
    ) -> str:
        crit_inc = sum(1 for i in incidents if i["priority"] == "CRITICAL")
        unassigned = sum(1 for i in incidents if not i.get("assigned_rescue_team"))
        avail_teams = sum(1 for t in rescue_teams if t.get("available", True))
        active_alerts = sum(1 for a in alerts if not a.acknowledged)
        return (
            f"**Current Situation Brief (SIMULATED/LIVE SESSION):**\n"
            f"- **Total Incidents:** {len(incidents)} (`{crit_inc}` CRITICAL, `{unassigned}` unassigned)\n"
            f"- **Available Rescue Teams:** {avail_teams}/{len(rescue_teams)}\n"
            f"- **Active Unacknowledged Alerts:** {active_alerts}"
        )
