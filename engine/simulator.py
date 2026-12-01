"""Signature Feature: Functional What-If Disaster Simulator."""

from __future__ import annotations

import copy
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from agents.rescue_agent import AllocationOutput
from engine.coordinator import MultiAgentCoordinator


@dataclass
class WhatIfParameters:
    """User-controlled scenario stress parameters for What-If simulation."""

    target_incident_id: str = "ALL"  # "ALL" or specific incident_id
    severity_delta: int = 0  # -2 .. +2
    additional_people: int = 0  # 0 .. +100
    road_override: Optional[str] = None  # None = Keep Current
    urgency_override: Optional[str] = None  # None = Keep Current
    unavailable_team_ids: List[str] = field(default_factory=list)
    reduce_available_teams_by: int = 0  # 0 .. N


class WhatIfSimulator:
    """Runs live multi-agent recalculation and compares Baseline vs What-If plans."""

    def __init__(self, coordinator: Optional[MultiAgentCoordinator] = None) -> None:
        self.coordinator = coordinator or MultiAgentCoordinator()

    def run_simulation(
        self,
        baseline_incidents: List[Dict[str, Any]],
        baseline_teams: List[Dict[str, Any]],
        facilities: List[Dict[str, Any]],
        params: WhatIfParameters,
    ) -> Dict[str, Any]:
        """Recalculate severity, risk scores, priorities, and team allocations."""
        # Ensure baseline has fresh coordination
        base_inc, base_alloc = self.coordinator.coordinate_rescue(baseline_incidents, baseline_teams)

        # Apply team availability reductions
        sim_teams = copy.deepcopy(baseline_teams)
        unavailable_set = set(params.unavailable_team_ids)
        for team in sim_teams:
            if team["team_id"] in unavailable_set:
                team["available"] = False

        if params.reduce_available_teams_by > 0:
            to_disable = int(params.reduce_available_teams_by)
            for team in reversed(sim_teams):
                if to_disable <= 0:
                    break
                if team.get("available", True):
                    team["available"] = False
                    to_disable -= 1

        # Re-evaluate targeted incidents through Agents 2 & 4
        sim_evaluated: List[Dict[str, Any]] = []
        for inc in base_inc:
            applies = params.target_incident_id == "ALL" or inc["incident_id"] == params.target_incident_id
            new_sev = int(inc["severity"])
            new_people = int(inc["detected_people"])
            new_road = str(inc["road_accessibility"])
            new_urgency = str(inc["urgency"])

            if applies:
                new_sev = max(1, min(5, new_sev + int(params.severity_delta)))
                new_people = max(0, new_people + int(params.additional_people))
                if params.road_override:
                    new_road = params.road_override
                if params.urgency_override:
                    new_urgency = params.urgency_override

            navic_meta = inc.get("agent_outputs", {}).get("navic", {})
            coords = inc.get("coordinates", {})
            vision_meta = inc.get("agent_outputs", {}).get("vision", {})

            # Recompute damage + risk directly with updated scenario parameters
            damage_res = self.coordinator.damage_agent.assess(
                disaster_type=inc["disaster_type"],
                reported_severity=new_sev,
                detected_people=new_people,
                detected_vehicles=int(inc.get("detected_vehicles", 0)),
                road_accessibility=new_road,
                field_notes=inc.get("field_notes", ""),
                vision_available=bool(vision_meta.get("model_available", False)),
            )

            risk_res = self.coordinator.risk_agent.score_incident(
                disaster_type=inc["disaster_type"],
                assessed_severity=damage_res.assessed_severity,
                people_count=new_people,
                urgency=new_urgency,
                road_accessibility=new_road,
                nearest_facility_km=navic_meta.get("nearest_facility_km"),
            )

            sim_inc = copy.deepcopy(inc)
            sim_inc["severity"] = new_sev
            sim_inc["assessed_severity"] = damage_res.assessed_severity
            sim_inc["severity_range"] = damage_res.severity_range
            sim_inc["detected_people"] = new_people
            sim_inc["road_accessibility"] = new_road
            sim_inc["urgency"] = new_urgency
            sim_inc["risk_score"] = risk_res.risk_score
            sim_inc["priority"] = risk_res.priority_category
            sim_inc["coordinates"] = copy.deepcopy(coords)
            sim_inc.setdefault("agent_outputs", {})["damage"] = {
                "assessed_severity": damage_res.assessed_severity,
                "severity_label": damage_res.severity_label,
                "uncertainty_margin": damage_res.uncertainty_margin,
                "severity_range": damage_res.severity_range,
                "field_indicators": damage_res.field_indicators,
                "explanation": damage_res.explanation,
                "limitation_notice": damage_res.limitation_notice,
            }
            sim_inc["agent_outputs"]["risk"] = {
                "risk_score": risk_res.risk_score,
                "priority_category": risk_res.priority_category,
                "factor_breakdown": risk_res.factor_breakdown,
                "explanation": risk_res.explanation,
            }
            sim_evaluated.append(sim_inc)

        sim_incidents, sim_alloc = self.coordinator.coordinate_rescue(sim_evaluated, sim_teams)
        comparisons = self._build_comparisons(base_inc, sim_incidents, params)
        summary = self._build_summary(base_inc, sim_incidents, base_alloc, sim_alloc, comparisons)

        return {
            "data_source_label": "SIMULATED_WHAT_IF",
            "parameters": {
                "target_incident_id": params.target_incident_id,
                "severity_delta": params.severity_delta,
                "additional_people": params.additional_people,
                "road_override": params.road_override or "Unchanged",
                "urgency_override": params.urgency_override or "Unchanged",
                "unavailable_team_ids": list(params.unavailable_team_ids),
                "reduce_available_teams_by": params.reduce_available_teams_by,
            },
            "baseline_incidents": base_inc,
            "simulated_incidents": sim_incidents,
            "simulated_teams": sim_teams,
            "baseline_allocation": base_alloc,
            "simulated_allocation": sim_alloc,
            "comparisons": comparisons,
            "shortage_warnings": sim_alloc.shortage_warnings,
            "summary": summary,
        }

    @staticmethod
    def _build_comparisons(
        base_inc: List[Dict[str, Any]],
        sim_inc: List[Dict[str, Any]],
        params: WhatIfParameters,
    ) -> List[Dict[str, Any]]:
        base_map = {i["incident_id"]: i for i in base_inc}
        sim_map = {i["incident_id"]: i for i in sim_inc}
        rows: List[Dict[str, Any]] = []

        for inc_id, b in base_map.items():
            s = sim_map[inc_id]
            b_score = float(b["risk_score"])
            s_score = float(s["risk_score"])
            delta = round(s_score - b_score, 2)

            b_team = b.get("assigned_rescue_team")
            s_team = s.get("assigned_rescue_team")
            if b_team == s_team:
                assign_status = "UNCHANGED" if b_team else "STILL_UNASSIGNED"
            elif b_team and not s_team:
                assign_status = "LOST_COVERAGE"
            elif not b_team and s_team:
                assign_status = "GAINED_COVERAGE"
            else:
                assign_status = "REASSIGNED"

            reasons: List[str] = []
            if s["severity"] != b["severity"]:
                reasons.append(f"Severity changed {b['severity']} -> {s['severity']}")
            if s["detected_people"] != b["detected_people"]:
                reasons.append(f"Affected people changed {b['detected_people']} -> {s['detected_people']}")
            if s["road_accessibility"] != b["road_accessibility"]:
                reasons.append(f"Road access changed {b['road_accessibility']} -> {s['road_accessibility']}")
            if s["urgency"] != b["urgency"]:
                reasons.append(f"Urgency changed {b['urgency']} -> {s['urgency']}")
            if s["priority"] != b["priority"]:
                reasons.append(f"Priority shifted {b['priority']} -> {s['priority']}")

            if assign_status == "LOST_COVERAGE":
                reasons.append(
                    f"Lost assigned team ({b_team}) due to higher-priority demand or reduced team availability"
                )
            elif assign_status == "GAINED_COVERAGE":
                reasons.append(f"Gained team ({s_team}) after priority/resource recalculation")
            elif assign_status == "REASSIGNED":
                reasons.append(f"Team switched from {b_team} to {s_team} under updated priority ranking")
            elif params.unavailable_team_ids or params.reduce_available_teams_by > 0:
                if not s_team:
                    reasons.append("Remains unassigned under constrained team availability")

            if not reasons:
                reasons.append("No parameters or allocation changed for this incident.")

            rows.append(
                {
                    "incident_id": inc_id,
                    "title": s["title"],
                    "disaster_type": s["disaster_type"],
                    "before_severity": b["severity"],
                    "after_severity": s["severity"],
                    "before_people": b["detected_people"],
                    "after_people": s["detected_people"],
                    "before_road": b["road_accessibility"],
                    "after_road": s["road_accessibility"],
                    "before_risk_score": b_score,
                    "after_risk_score": s_score,
                    "risk_delta": delta,
                    "before_priority": b["priority"],
                    "after_priority": s["priority"],
                    "priority_changed": b["priority"] != s["priority"],
                    "before_team": b_team,
                    "after_team": s_team,
                    "assignment_status_change": assign_status,
                    "change_reason": "; ".join(reasons),
                    "after_recommended_response": s.get("recommended_response", ""),
                }
            )

        rows.sort(key=lambda r: -r["after_risk_score"])
        return rows

    @staticmethod
    def _build_summary(
        base_inc: List[Dict[str, Any]],
        sim_inc: List[Dict[str, Any]],
        base_alloc: AllocationOutput,
        sim_alloc: AllocationOutput,
        comparisons: List[Dict[str, Any]],
    ) -> Dict[str, Any]:
        newly_unassigned = [
            c["incident_id"] for c in comparisons if c["assignment_status_change"] == "LOST_COVERAGE"
        ]
        gained_coverage = [
            c["incident_id"] for c in comparisons if c["assignment_status_change"] == "GAINED_COVERAGE"
        ]
        priority_changes = sum(1 for c in comparisons if c["priority_changed"])
        avg_before = round(sum(i["risk_score"] for i in base_inc) / max(1, len(base_inc)), 2)
        avg_after = round(sum(i["risk_score"] for i in sim_inc) / max(1, len(sim_inc)), 2)

        return {
            "total_incidents": len(sim_inc),
            "available_teams_before": base_alloc.available_team_count,
            "available_teams_after": sim_alloc.available_team_count,
            "assigned_before": base_alloc.assigned_count,
            "assigned_after": sim_alloc.assigned_count,
            "unassigned_before": base_alloc.unassigned_count,
            "unassigned_after": sim_alloc.unassigned_count,
            "newly_unassigned_ids": newly_unassigned,
            "gained_coverage_ids": gained_coverage,
            "priority_changes_count": priority_changes,
            "avg_risk_before": avg_before,
            "avg_risk_after": avg_after,
            "avg_risk_delta": round(avg_after - avg_before, 2),
        }
