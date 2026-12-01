"""Central Multi-Agent Coordination Engine connecting all five RESQ-X agents."""

from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

from agents.damage_agent import DamageAssessmentAgent
from agents.navic_agent import NavICAgent, NavICLocationResult
from agents.rescue_agent import AllocationOutput, RescueCoordinationAgent
from agents.risk_agent import RiskAndPriorityAgent
from agents.vision_agent import VisionAgent, VisionAnalysisResult
from config import SAMPLE_SCENARIOS_PATH
from utils.validators import sanitize_text


class MultiAgentCoordinator:
    """Connects Vision -> Damage -> NavIC -> Risk -> Rescue agents."""

    def __init__(
        self,
        vision_agent: Optional[VisionAgent] = None,
        damage_agent: Optional[DamageAssessmentAgent] = None,
        navic_agent: Optional[NavICAgent] = None,
        risk_agent: Optional[RiskAndPriorityAgent] = None,
        rescue_agent: Optional[RescueCoordinationAgent] = None,
    ) -> None:
        self.vision_agent = vision_agent or VisionAgent()
        self.damage_agent = damage_agent or DamageAssessmentAgent()
        self.navic_agent = navic_agent or NavICAgent()
        self.risk_agent = risk_agent or RiskAndPriorityAgent()
        self.rescue_agent = rescue_agent or RescueCoordinationAgent()

    @staticmethod
    def load_sample_scenarios(path: Path = SAMPLE_SCENARIOS_PATH) -> Dict[str, Any]:
        """Load simulated sample scenarios, teams, and facilities from JSON."""
        with open(path, "r", encoding="utf-8") as fh:
            return json.load(fh)

    def evaluate_incident(
        self,
        incident_id: str,
        title: str,
        disaster_type: str,
        reported_severity: int,
        urgency: str,
        road_accessibility: str,
        field_notes: str = "",
        navic_payload: Optional[Union[str, Dict[str, Any]]] = None,
        manual_coords: Optional[Tuple[float, float]] = None,
        image_bytes: Optional[bytes] = None,
        vision_result: Optional[VisionAnalysisResult] = None,
        manual_people_override: Optional[int] = None,
        manual_vehicles_override: int = 0,
        facilities: Optional[List[Dict[str, Any]]] = None,
        data_source_label: str = "USER_ANALYSIS",
    ) -> Tuple[bool, Optional[Dict[str, Any]], str]:
        """Execute Agents 1–4 for a single incident and return structured incident dict."""
        # Agent 1: Vision Agent
        if vision_result is None and image_bytes is not None:
            vision_result = self.vision_agent.analyze_image_bytes(image_bytes)

        if vision_result is not None and vision_result.model_available:
            detected_people = (
                manual_people_override
                if manual_people_override is not None
                else vision_result.people_count
            )
            detected_vehicles = max(vision_result.vehicle_count, manual_vehicles_override)
            vision_available = True
            vision_summary = vision_result.summary
            vision_detections = vision_result.detections
        else:
            detected_people = int(manual_people_override or 0)
            detected_vehicles = int(manual_vehicles_override or 0)
            vision_available = False
            vision_summary = (
                vision_result.summary
                if vision_result is not None
                else "No image analyzed for this incident; using field-reported people/vehicle counts."
            )
            vision_detections = []

        # Agent 3: NavIC / Geospatial Agent
        navic_res: NavICLocationResult
        if navic_payload is not None:
            navic_res = self.navic_agent.process_receiver_payload(
                navic_payload,
                facilities=facilities,
            )
        elif manual_coords is not None:
            navic_res = self.navic_agent.process_manual_coordinates(
                manual_coords[0],
                manual_coords[1],
                facilities=facilities,
            )
        else:
            return False, None, "Either a NavIC payload or manual coordinates must be provided."

        if not navic_res.is_valid:
            return False, None, f"Geospatial validation failed: {navic_res.validation_message}"

        # Agent 2: Damage Assessment Agent
        damage_res = self.damage_agent.assess(
            disaster_type=disaster_type,
            reported_severity=reported_severity,
            detected_people=detected_people,
            detected_vehicles=detected_vehicles,
            road_accessibility=road_accessibility,
            field_notes=field_notes,
            vision_available=vision_available,
        )

        # Agent 4: Risk and Priority Agent
        risk_res = self.risk_agent.score_incident(
            disaster_type=disaster_type,
            assessed_severity=damage_res.assessed_severity,
            people_count=detected_people,
            urgency=urgency,
            road_accessibility=road_accessibility,
            nearest_facility_km=navic_res.nearest_facility_km,
        )

        record: Dict[str, Any] = {
            "incident_id": sanitize_text(incident_id, 64),
            "title": sanitize_text(title, 180),
            "disaster_type": disaster_type,
            "severity": int(reported_severity),
            "assessed_severity": damage_res.assessed_severity,
            "severity_range": damage_res.severity_range,
            "urgency": urgency,
            "detected_people": int(detected_people),
            "detected_vehicles": int(detected_vehicles),
            "risk_score": risk_res.risk_score,
            "priority": risk_res.priority_category,
            "coordinates": {
                "latitude": navic_res.latitude,
                "longitude": navic_res.longitude,
                "altitude_m": navic_res.altitude_m,
                "in_india_region": navic_res.in_india_region,
            },
            "positioning_source": navic_res.positioning_source,
            "positioning_status": navic_res.positioning_status,
            "is_simulated": navic_res.is_simulated,
            "road_accessibility": road_accessibility,
            "field_notes": sanitize_text(field_notes, 600),
            "assigned_rescue_team": None,
            "assigned_team_id": None,
            "recommended_response": "Pending rescue coordination.",
            "data_source_label": data_source_label,
            "agent_outputs": {
                "vision": {
                    "model_available": vision_available,
                    "people_count": detected_people,
                    "vehicle_count": detected_vehicles,
                    "summary": vision_summary,
                    "detections": vision_detections,
                    "disclaimer": VisionAgent.DISCLAIMER,
                },
                "damage": {
                    "assessed_severity": damage_res.assessed_severity,
                    "severity_label": damage_res.severity_label,
                    "uncertainty_margin": damage_res.uncertainty_margin,
                    "severity_range": damage_res.severity_range,
                    "field_indicators": damage_res.field_indicators,
                    "explanation": damage_res.explanation,
                    "limitation_notice": damage_res.limitation_notice,
                },
                "navic": {
                    "receiver_id": navic_res.receiver_id,
                    "positioning_source": navic_res.positioning_source,
                    "positioning_status": navic_res.positioning_status,
                    "timestamp_utc": navic_res.timestamp_utc,
                    "altitude_m": navic_res.altitude_m,
                    "quality_metadata": navic_res.quality_metadata,
                    "nearest_facility_name": navic_res.nearest_facility_name,
                    "nearest_facility_km": navic_res.nearest_facility_km,
                    "validation_message": navic_res.validation_message,
                },
                "risk": {
                    "risk_score": risk_res.risk_score,
                    "priority_category": risk_res.priority_category,
                    "factor_breakdown": risk_res.factor_breakdown,
                    "explanation": risk_res.explanation,
                },
            },
        }
        return True, record, "Incident evaluated by Agents 1–4."

    def coordinate_rescue(
        self,
        incidents: List[Dict[str, Any]],
        rescue_teams: List[Dict[str, Any]],
    ) -> Tuple[List[Dict[str, Any]], AllocationOutput]:
        """Run Agent 5 across all evaluated incidents and attach team allocations."""
        updated = copy.deepcopy(incidents)
        alloc_output = self.rescue_agent.allocate_teams(updated, rescue_teams)
        alloc_by_id = {a["incident_id"]: a for a in alloc_output.allocations}

        for inc in updated:
            alloc = alloc_by_id.get(inc["incident_id"])
            if alloc:
                inc["assigned_rescue_team"] = alloc["team_name"]
                inc["assigned_team_id"] = alloc["team_id"]
                inc["recommended_response"] = alloc["recommended_response"]
                inc.setdefault("agent_outputs", {})["rescue"] = alloc

        return updated, alloc_output

    def build_demo_state(
        self,
        path: Path = SAMPLE_SCENARIOS_PATH,
    ) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], List[Dict[str, Any]], AllocationOutput]:
        """Load simulated scenarios and run the full 5-agent coordination pipeline."""
        raw = self.load_sample_scenarios(path)
        facilities = raw.get("facilities", [])
        teams = raw.get("rescue_teams", [])
        evaluated: List[Dict[str, Any]] = []

        for item in raw.get("incidents", []):
            ok, record, _ = self.evaluate_incident(
                incident_id=item["incident_id"],
                title=item["title"],
                disaster_type=item["disaster_type"],
                reported_severity=item["reported_severity"],
                urgency=item["urgency"],
                road_accessibility=item["road_accessibility"],
                field_notes=item.get("field_notes", ""),
                navic_payload=item.get("navic_payload"),
                manual_people_override=item.get("detected_people", 0),
                manual_vehicles_override=item.get("detected_vehicles", 0),
                facilities=facilities,
                data_source_label="SIMULATED",
            )
            if ok and record is not None:
                evaluated.append(record)

        coordinated, alloc_output = self.coordinate_rescue(evaluated, teams)
        return coordinated, teams, facilities, alloc_output
