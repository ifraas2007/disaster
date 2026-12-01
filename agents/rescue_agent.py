"""Agent 5: Deterministic Rescue Coordination & Team Allocation Agent."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Set, Tuple

from agents.navic_agent import haversine_km


@dataclass
class AllocationOutput:
    """Complete allocation plan across all incidents."""

    allocations: List[Dict[str, Any]]
    assigned_count: int
    unassigned_count: int
    available_team_count: int
    shortage_warnings: List[str]


class RescueCoordinationAgent:
    """Agent 5: Allocates rescue teams deterministically without double-booking."""

    def allocate_teams(
        self,
        incidents: List[Dict[str, Any]],
        rescue_teams: List[Dict[str, Any]],
    ) -> AllocationOutput:
        """Assign each available team to at most one incident, prioritized by risk score."""
        # Sort highest risk score first; deterministic tie-breakers
        ordered_incidents = sorted(
            incidents,
            key=lambda inc: (
                -float(inc.get("risk_score", 0.0)),
                -float(inc.get("severity", 0)),
                -int(inc.get("detected_people", 0)),
                str(inc.get("incident_id", "")),
            ),
        )

        available_teams = [t for t in rescue_teams if t.get("available", True)]
        assigned_team_ids: Set[str] = set()
        allocations: List[Dict[str, Any]] = []
        shortage_warnings: List[str] = []

        for inc in ordered_incidents:
            inc_id = str(inc.get("incident_id", ""))
            disaster = str(inc.get("disaster_type", "Flood"))
            priority = str(inc.get("priority", "LOW"))
            risk_score = float(inc.get("risk_score", 0.0))
            people = int(inc.get("detected_people", 0))
            road_state = str(inc.get("road_accessibility", "Clear"))
            coords = inc.get("coordinates") or {}
            inc_lat = coords.get("latitude")
            inc_lon = coords.get("longitude")

            candidates: List[Tuple[float, str, Dict[str, Any], str]] = []
            for team in available_teams:
                t_id = str(team["team_id"])
                if t_id in assigned_team_ids:
                    continue

                caps = team.get("capabilities") or [team.get("specialty", "")]
                is_primary = team.get("specialty") == disaster
                is_multi = team.get("specialty") == "Multi-Hazard"
                is_capable = disaster in caps

                # Require at least capability match unless we allow cross-trained multi-hazard
                if not (is_primary or is_multi or is_capable):
                    continue

                score = 0.0
                match_notes: List[str] = []
                if is_primary:
                    score += 40.0
                    match_notes.append(f"primary {disaster} specialty")
                elif is_capable:
                    score += 25.0
                    match_notes.append(f"cross-trained for {disaster}")
                elif is_multi:
                    score += 20.0
                    match_notes.append("multi-hazard capability")

                capacity = int(team.get("capacity_people", 0))
                if capacity >= max(1, people):
                    score += 20.0
                    match_notes.append(f"capacity {capacity} >= {people} people")
                else:
                    ratio = capacity / max(1, people)
                    score += round(20.0 * ratio, 1)
                    match_notes.append(f"partial capacity ({capacity}/{people} people)")

                dist_km: Optional[float] = None
                if inc_lat is not None and inc_lon is not None and team.get("latitude") is not None:
                    dist_km = haversine_km(
                        float(inc_lat),
                        float(inc_lon),
                        float(team["latitude"]),
                        float(team["longitude"]),
                    )
                    # Closer staging base gets higher score (up to +20 pts)
                    proximity_bonus = max(0.0, 20.0 - min(20.0, dist_km / 100.0))
                    score += proximity_bonus
                    match_notes.append(f"distance {dist_km:.1f} km")

                reason_detail = ", ".join(match_notes)
                candidates.append((score, t_id, team, reason_detail))

            if candidates:
                # Highest suitability score; tie-break alphabetically by team_id
                candidates.sort(key=lambda item: (-item[0], item[1]))
                best_score, best_id, best_team, detail = candidates[0]
                assigned_team_ids.add(best_id)
                reason = (
                    f"Assigned {best_team['name']} to [{priority}] {inc_id} (score {risk_score:.1f}) "
                    f"based on {detail}."
                )
                recommended_action = self._recommend_action(
                    disaster=disaster,
                    priority=priority,
                    road_state=road_state,
                    assigned_team=best_team["name"],
                )
                allocations.append(
                    {
                        "incident_id": inc_id,
                        "disaster_type": disaster,
                        "priority": priority,
                        "risk_score": risk_score,
                        "status": "ASSIGNED",
                        "team_id": best_id,
                        "team_name": best_team["name"],
                        "suitability_score": round(best_score, 1),
                        "reason": reason,
                        "recommended_response": recommended_action,
                    }
                )
            else:
                reason = self._unassigned_reason(
                    disaster=disaster,
                    available_teams=available_teams,
                    assigned_team_ids=assigned_team_ids,
                )
                if priority in ("CRITICAL", "HIGH"):
                    shortage_warnings.append(
                        f"SHORTAGE ALERT [{priority}]: {inc_id} ({disaster}, risk {risk_score:.1f}) has NO assigned rescue team — {reason}"
                    )
                recommended_action = self._recommend_action(
                    disaster=disaster,
                    priority=priority,
                    road_state=road_state,
                    assigned_team=None,
                )
                allocations.append(
                    {
                        "incident_id": inc_id,
                        "disaster_type": disaster,
                        "priority": priority,
                        "risk_score": risk_score,
                        "status": "UNASSIGNED",
                        "team_id": None,
                        "team_name": None,
                        "suitability_score": 0.0,
                        "reason": reason,
                        "recommended_response": recommended_action,
                    }
                )

        assigned_count = sum(1 for a in allocations if a["status"] == "ASSIGNED")
        unassigned_count = len(allocations) - assigned_count

        if unassigned_count > 0 and not shortage_warnings:
            shortage_warnings.append(
                f"Capacity Notice: {unassigned_count} lower-priority incident(s) remain unassigned due to limited available teams ({len(available_teams)} available)."
            )

        return AllocationOutput(
            allocations=allocations,
            assigned_count=assigned_count,
            unassigned_count=unassigned_count,
            available_team_count=len(available_teams),
            shortage_warnings=shortage_warnings,
        )

    @staticmethod
    def _unassigned_reason(
        disaster: str,
        available_teams: List[Dict[str, Any]],
        assigned_team_ids: Set[str],
    ) -> str:
        if not available_teams:
            return "Zero rescue teams are currently marked available."
        remaining = [t for t in available_teams if t["team_id"] not in assigned_team_ids]
        if not remaining:
            return f"All {len(available_teams)} available rescue team(s) are already deployed to higher-priority incidents."
        return f"Remaining {len(remaining)} team(s) lack {disaster} response capability."

    @staticmethod
    def _recommend_action(
        disaster: str,
        priority: str,
        road_state: str,
        assigned_team: Optional[str],
    ) -> str:
        """Generate actionable operational recommendation."""
        route_note = ""
        if road_state == "Blocked / Cut Off":
            route_note = "Primary road blocked: deploy air/boat staging or route clearance before heavy vehicle ingress. "
        elif road_state == "Severely Restricted":
            route_note = "Restricted road: dispatch lightweight forward unit and clear debris corridor. "
        elif road_state == "Partially Blocked":
            route_note = "Partial blockage: coordinate traffic clearance along approach corridor. "

        hazard_action = {
            "Flood": "Stage inflatable boats, lifejackets, and waterborne medical evacuation.",
            "Earthquake": "Prioritize search-and-rescue triage, medical stabilization, and safe open-ground assembly.",
            "Cyclone": "Establish wind-sheltered evacuation corridor, power/tree clearance, and emergency medical kit drop.",
        }.get(disaster, "Deploy rapid assessment and relief supplies.")

        if assigned_team:
            return f"[{priority}] Dispatch {assigned_team}. {route_note}{hazard_action}"
        return f"[{priority} - ESCALATE] Mutual-aid / reserve unit required immediately. {route_note}{hazard_action}"
