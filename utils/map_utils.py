"""Folium geospatial visualization utilities for RESQ-X."""

from __future__ import annotations

import html
from typing import Any, Dict, List, Optional

import folium

_PRIORITY_COLORS = {
    "CRITICAL": "red",
    "HIGH": "orange",
    "MEDIUM": "blue",
    "LOW": "green",
}

_DISASTER_ICONS = {
    "Flood": "tint",
    "Earthquake": "warning-sign",
    "Cyclone": "cloud",
}

_ROAD_LINE_COLORS = {
    "Clear": "#10B981",
    "Partially Blocked": "#FFB020",
    "Severely Restricted": "#F97316",
    "Blocked / Cut Off": "#FF3B5C",
}


def filter_incidents_for_map(
    incidents: List[Dict[str, Any]],
    disaster_types: Optional[List[str]] = None,
    priorities: Optional[List[str]] = None,
    min_severity: int = 1,
    rescue_status: str = "All",
) -> List[Dict[str, Any]]:
    """Filter incident records for map rendering."""
    filtered: List[Dict[str, Any]] = []
    for inc in incidents:
        if disaster_types and inc.get("disaster_type") not in disaster_types:
            continue
        if priorities and inc.get("priority") not in priorities:
            continue
        if int(inc.get("severity", 1)) < min_severity:
            continue
        assigned = bool(inc.get("assigned_rescue_team"))
        if rescue_status == "Assigned" and not assigned:
            continue
        if rescue_status == "Unassigned" and assigned:
            continue
        filtered.append(inc)
    return filtered


def build_rescue_map(
    incidents: List[Dict[str, Any]],
    rescue_teams: List[Dict[str, Any]],
    facilities: List[Dict[str, Any]],
    show_roads: bool = True,
) -> folium.Map:
    """Build an interactive Folium command map of incidents, teams, and simulated facilities."""
    # Center on India or average of visible points
    valid_coords = [
        (inc["coordinates"]["latitude"], inc["coordinates"]["longitude"])
        for inc in incidents
        if inc.get("coordinates")
    ]
    if valid_coords:
        center_lat = sum(c[0] for c in valid_coords) / len(valid_coords)
        center_lon = sum(c[1] for c in valid_coords) / len(valid_coords)
        zoom = 5 if len(valid_coords) > 1 else 10
    else:
        center_lat, center_lon, zoom = 22.5, 79.0, 5

    fmap = folium.Map(
        location=[center_lat, center_lon],
        zoom_start=zoom,
        tiles="OpenStreetMap",
        control_scale=True,
    )

    incident_group = folium.FeatureGroup(name="Disaster Incidents", show=True)
    team_group = folium.FeatureGroup(name="Rescue Teams (SIMULATED)", show=True)
    facility_group = folium.FeatureGroup(name="Hospitals & Relief Centres (SIMULATED)", show=True)
    road_group = folium.FeatureGroup(name="Road Accessibility Links", show=show_roads)

    # Index team coords for drawing assignment lines when assigned
    team_lookup = {t["team_id"]: t for t in rescue_teams}

    for inc in incidents:
        coords = inc.get("coordinates") or {}
        lat = coords.get("latitude")
        lon = coords.get("longitude")
        if lat is None or lon is None:
            continue

        priority = str(inc.get("priority", "LOW"))
        disaster = str(inc.get("disaster_type", "Flood"))
        inc_id = html.escape(str(inc.get("incident_id", "")))
        title = html.escape(str(inc.get("title", "Incident")))
        road_state = str(inc.get("road_accessibility", "Clear"))
        team_name = html.escape(str(inc.get("assigned_rescue_team") or "UNASSIGNED"))
        pos_source = html.escape(str(inc.get("positioning_source", "SIMULATED")))
        rec_resp = html.escape(str(inc.get("recommended_response", "")))
        data_label = html.escape(str(inc.get("data_source_label", "SIMULATED")))

        popup_html = f"""
        <div style="font-family: sans-serif; min-width: 240px; color: #0f172a;">
            <div style="font-weight: 700; font-size: 13px; margin-bottom: 4px;">
                [{html.escape(priority)}] {inc_id} — {html.escape(disaster)}
            </div>
            <div style="font-size: 12px; margin-bottom: 6px;"><b>Location:</b> {title}</div>
            <div style="font-size: 12px;"><b>Data Label:</b> {data_label}</div>
            <div style="font-size: 12px;"><b>Severity:</b> {inc.get('severity')}/5 | <b>Risk Score:</b> {inc.get('risk_score'):.1f}/100</div>
            <div style="font-size: 12px;"><b>People Detected/Affected:</b> {inc.get('detected_people')}</div>
            <div style="font-size: 12px;"><b>Road Access:</b> {html.escape(road_state)}</div>
            <div style="font-size: 12px;"><b>NavIC/Pos Source:</b> {pos_source}</div>
            <div style="font-size: 12px;"><b>Assigned Team:</b> {team_name}</div>
            <div style="font-size: 11px; margin-top: 6px; color: #334155;"><b>Action:</b> {rec_resp}</div>
        </div>
        """

        folium.Marker(
            location=[lat, lon],
            tooltip=f"[{priority}] {inc_id} ({disaster}) — Road: {road_state}",
            popup=folium.Popup(popup_html, max_width=320),
            icon=folium.Icon(
                color=_PRIORITY_COLORS.get(priority, "blue"),
                icon=_DISASTER_ICONS.get(disaster, "info-sign"),
                prefix="glyphicon",
            ),
        ).add_to(incident_group)

        # Draw road accessibility status indicator to nearest facility or assigned team
        if show_roads:
            assigned_id = inc.get("assigned_team_id")
            target = team_lookup.get(assigned_id) if assigned_id else None
            if target is None and facilities:
                # Connect to closest simulated facility purely to visualize local road state
                target = min(
                    facilities,
                    key=lambda f: (f["latitude"] - lat) ** 2 + (f["longitude"] - lon) ** 2,
                )
            if target:
                line_color = _ROAD_LINE_COLORS.get(road_state, "#94A3B8")
                dash = "8, 6" if road_state in ("Severely Restricted", "Blocked / Cut Off") else None
                folium.PolyLine(
                    locations=[[lat, lon], [target["latitude"], target["longitude"]]],
                    color=line_color,
                    weight=3,
                    opacity=0.8,
                    dash_array=dash,
                    tooltip=f"Road Accessibility ({inc_id}): {road_state} [SIMULATED LINK]",
                ).add_to(road_group)

    for team in rescue_teams:
        status_label = "AVAILABLE" if team.get("available", True) else "UNAVAILABLE"
        t_popup = (
            f"<b>{html.escape(team['name'])}</b><br>"
            f"ID: {html.escape(team['team_id'])}<br>"
            f"Specialty: {html.escape(team['specialty'])}<br>"
            f"Status: {status_label}<br>"
            f"Capacity: {team.get('capacity_people', 0)} people<br>"
            f"<i>SIMULATED DEMO RESOURCE</i>"
        )
        folium.Marker(
            location=[team["latitude"], team["longitude"]],
            tooltip=f"[TEAM - {status_label}] {team['team_id']} ({team['specialty']})",
            popup=folium.Popup(t_popup, max_width=280),
            icon=folium.Icon(
                color="cadetblue" if team.get("available", True) else "gray",
                icon="plus-sign",
                prefix="glyphicon",
            ),
        ).add_to(team_group)

    for fac in facilities:
        is_hospital = fac.get("facility_type") == "Hospital"
        f_popup = (
            f"<b>{html.escape(fac['name'])}</b><br>"
            f"Type: {html.escape(fac.get('facility_type', 'Facility'))}<br>"
            f"Capacity: {fac.get('capacity', 'N/A')}<br>"
            f"<i>{html.escape(fac.get('data_label', 'SIMULATED'))} DEMO FACILITY</i>"
        )
        folium.Marker(
            location=[fac["latitude"], fac["longitude"]],
            tooltip=f"[{fac.get('facility_type', 'Facility').upper()} - SIMULATED] {fac['name']}",
            popup=folium.Popup(f_popup, max_width=280),
            icon=folium.Icon(
                color="lightred" if is_hospital else "lightgreen",
                icon="heart" if is_hospital else "home",
                prefix="glyphicon",
            ),
        ).add_to(facility_group)

    incident_group.add_to(fmap)
    team_group.add_to(fmap)
    facility_group.add_to(fmap)
    road_group.add_to(fmap)
    folium.LayerControl(collapsed=False).add_to(fmap)
    return fmap
