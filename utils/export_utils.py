"""Validated CSV, GeoJSON, and Simulation Comparison export utilities."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from typing import Any, Dict, List, Tuple

import pandas as pd

from config import APP_VERSION
from utils.validators import sanitize_csv_cell, sanitize_text, validate_coordinates


def utc_timestamp_iso() -> str:
    """Return ISO-8601 UTC timestamp string."""
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def validate_export_records(records: List[Dict[str, Any]]) -> Tuple[bool, str]:
    """Validate structured incident records prior to export."""
    if not records:
        return False, "No incident records available to export."

    for idx, rec in enumerate(records):
        if not rec.get("incident_id"):
            return False, f"Record at index {idx} is missing required 'incident_id'."
        coords = rec.get("coordinates") or {}
        coord_check = validate_coordinates(coords.get("latitude"), coords.get("longitude"))
        if not coord_check.is_valid:
            return False, f"Record {rec.get('incident_id')} has invalid coordinates: {coord_check.message}"

    return True, "Export payload validated."


def build_incidents_csv(records: List[Dict[str, Any]]) -> Tuple[bool, str, bytes]:
    """Generate validated, formula-safe Incident Report CSV bytes."""
    ok, msg = validate_export_records(records)
    if not ok:
        return False, msg, b""

    export_ts = utc_timestamp_iso()
    rows = []
    for rec in records:
        coords = rec.get("coordinates") or {}
        rows.append(
            {
                "export_timestamp_utc": export_ts,
                "data_source_label": sanitize_csv_cell(rec.get("data_source_label", "SIMULATED")),
                "incident_id": sanitize_csv_cell(rec.get("incident_id", "")),
                "title": sanitize_csv_cell(sanitize_text(rec.get("title", ""), 200)),
                "disaster_type": sanitize_csv_cell(rec.get("disaster_type", "")),
                "severity_level": rec.get("severity", ""),
                "urgency": sanitize_csv_cell(rec.get("urgency", "")),
                "detected_people": rec.get("detected_people", 0),
                "risk_score": rec.get("risk_score", 0.0),
                "priority": sanitize_csv_cell(rec.get("priority", "")),
                "latitude": coords.get("latitude"),
                "longitude": coords.get("longitude"),
                "positioning_source": sanitize_csv_cell(rec.get("positioning_source", "")),
                "road_accessibility": sanitize_csv_cell(rec.get("road_accessibility", "")),
                "assigned_rescue_team": sanitize_csv_cell(rec.get("assigned_rescue_team") or "UNASSIGNED"),
                "recommended_response": sanitize_csv_cell(sanitize_text(rec.get("recommended_response", ""), 300)),
            }
        )

    df = pd.DataFrame(rows)
    return True, "Incident CSV generated successfully.", df.to_csv(index=False).encode("utf-8")


def build_allocations_csv(
    allocations: List[Dict[str, Any]],
    data_source_label: str = "SIMULATED",
) -> Tuple[bool, str, bytes]:
    """Generate validated Rescue Allocation CSV bytes."""
    if not allocations:
        return False, "No rescue allocation records available to export.", b""

    export_ts = utc_timestamp_iso()
    rows = []
    for alloc in allocations:
        rows.append(
            {
                "export_timestamp_utc": export_ts,
                "data_source_label": sanitize_csv_cell(data_source_label),
                "incident_id": sanitize_csv_cell(alloc.get("incident_id", "")),
                "disaster_type": sanitize_csv_cell(alloc.get("disaster_type", "")),
                "priority": sanitize_csv_cell(alloc.get("priority", "")),
                "risk_score": alloc.get("risk_score", 0.0),
                "assignment_status": sanitize_csv_cell(alloc.get("status", "")),
                "assigned_team_id": sanitize_csv_cell(alloc.get("team_id") or "NONE"),
                "assigned_team_name": sanitize_csv_cell(alloc.get("team_name") or "UNASSIGNED"),
                "allocation_reason": sanitize_csv_cell(sanitize_text(alloc.get("reason", ""), 350)),
            }
        )

    df = pd.DataFrame(rows)
    return True, "Rescue allocation CSV generated successfully.", df.to_csv(index=False).encode("utf-8")


def build_incidents_geojson(records: List[Dict[str, Any]]) -> Tuple[bool, str, bytes]:
    """Generate validated GeoJSON FeatureCollection of disaster incidents."""
    ok, msg = validate_export_records(records)
    if not ok:
        return False, msg, b""

    features = []
    for rec in records:
        coords = rec["coordinates"]
        features.append(
            {
                "type": "Feature",
                "geometry": {
                    "type": "Point",
                    "coordinates": [float(coords["longitude"]), float(coords["latitude"])],
                },
                "properties": {
                    "incident_id": rec["incident_id"],
                    "title": sanitize_text(rec.get("title", ""), 200),
                    "disaster_type": rec.get("disaster_type"),
                    "severity": rec.get("severity"),
                    "urgency": rec.get("urgency"),
                    "detected_people": rec.get("detected_people"),
                    "risk_score": rec.get("risk_score"),
                    "priority": rec.get("priority"),
                    "positioning_source": rec.get("positioning_source"),
                    "road_accessibility": rec.get("road_accessibility"),
                    "assigned_rescue_team": rec.get("assigned_rescue_team") or "UNASSIGNED",
                    "recommended_response": sanitize_text(rec.get("recommended_response", ""), 300),
                    "data_source_label": rec.get("data_source_label", "SIMULATED"),
                },
            }
        )

    geojson = {
        "type": "FeatureCollection",
        "metadata": {
            "platform": "RESQ-X",
            "version": APP_VERSION,
            "generated_at_utc": utc_timestamp_iso(),
            "notice": "Demo/simulated coordinates are explicitly labelled in each feature's data_source_label and positioning_source.",
        },
        "features": features,
    }
    return True, "GeoJSON generated successfully.", json.dumps(geojson, indent=2).encode("utf-8")


def build_simulation_report_json(simulation_result: Dict[str, Any]) -> Tuple[bool, str, bytes]:
    """Generate validated What-If Simulation Comparison JSON report."""
    if not simulation_result or "comparisons" not in simulation_result:
        return False, "No simulation comparison data available to export.", b""

    payload = {
        "report_type": "RESQ-X What-If Simulation Comparison",
        "generated_at_utc": utc_timestamp_iso(),
        "data_source_label": simulation_result.get("data_source_label", "SIMULATED"),
        "parameters": simulation_result.get("parameters", {}),
        "summary": simulation_result.get("summary", {}),
        "shortage_warnings": simulation_result.get("shortage_warnings", []),
        "comparisons": simulation_result.get("comparisons", []),
    }
    return True, "Simulation comparison report generated successfully.", json.dumps(payload, indent=2).encode("utf-8")


def build_simulation_report_csv(simulation_result: Dict[str, Any]) -> Tuple[bool, str, bytes]:
    """Generate validated What-If Simulation Comparison CSV report."""
    comparisons = simulation_result.get("comparisons") if simulation_result else None
    if not comparisons:
        return False, "No simulation comparison rows available to export.", b""

    export_ts = utc_timestamp_iso()
    rows = []
    for row in comparisons:
        rows.append(
            {
                "export_timestamp_utc": export_ts,
                "data_source_label": sanitize_csv_cell(simulation_result.get("data_source_label", "SIMULATED")),
                "incident_id": sanitize_csv_cell(row.get("incident_id", "")),
                "disaster_type": sanitize_csv_cell(row.get("disaster_type", "")),
                "before_risk_score": row.get("before_risk_score"),
                "after_risk_score": row.get("after_risk_score"),
                "risk_delta": row.get("risk_delta"),
                "before_priority": sanitize_csv_cell(row.get("before_priority", "")),
                "after_priority": sanitize_csv_cell(row.get("after_priority", "")),
                "before_team": sanitize_csv_cell(row.get("before_team") or "UNASSIGNED"),
                "after_team": sanitize_csv_cell(row.get("after_team") or "UNASSIGNED"),
                "change_reason": sanitize_csv_cell(sanitize_text(row.get("change_reason", ""), 400)),
            }
        )

    df = pd.DataFrame(rows)
    return True, "Simulation comparison CSV generated successfully.", df.to_csv(index=False).encode("utf-8")
