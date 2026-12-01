"""RESQ-X: NavIC-Enabled Multi-Disaster Intelligence & Autonomous Rescue Simulator."""

from __future__ import annotations

import hashlib
import json
from typing import Any, Dict, List, Optional

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from streamlit_folium import st_folium

from agents.chatbot_agent import RESQChatbotAgent
from agents.vision_agent import VisionAgent, VisionAnalysisResult
from config import (
    APP_SUBTITLE,
    APP_TITLE,
    APP_VERSION,
    PRIORITY_CATEGORIES,
    ROAD_ACCESSIBILITY_STATES,
    SEVERITY_LEVELS,
    SUPPORTED_DISASTERS,
    THEME_COLORS,
    URGENCY_LEVELS,
)
from engine.alerts import AlertEngine, AlertRecord
from engine.coordinator import MultiAgentCoordinator
from engine.simulator import WhatIfParameters, WhatIfSimulator
from utils.export_utils import (
    build_allocations_csv,
    build_incidents_csv,
    build_incidents_geojson,
    build_simulation_report_csv,
    build_simulation_report_json,
    utc_timestamp_iso,
)
from utils.map_utils import build_rescue_map, filter_incidents_for_map
from utils.validators import sanitize_text, validate_image_upload, validate_incident_inputs

st.set_page_config(
    page_title=f"{APP_TITLE} — Disaster Intelligence Command",
    page_icon="🛰️",
    layout="wide",
    initial_sidebar_state="expanded",
)


def inject_custom_css() -> None:
    """Apply dark navy emergency command-centre styling with accessible contrast."""
    st.markdown(
        f"""
        <style>
        .stApp {{
            background-color: {THEME_COLORS['bg_primary']};
            color: {THEME_COLORS['text_primary']};
        }}
        section[data-testid="stSidebar"] {{
            background-color: #091526;
            border-right: 1px solid {THEME_COLORS['border']};
        }}
        .resqx-card {{
            background: linear-gradient(145deg, {THEME_COLORS['bg_card']}, {THEME_COLORS['bg_card_alt']});
            border: 1px solid {THEME_COLORS['border']};
            border-radius: 12px;
            padding: 16px 18px;
            margin-bottom: 12px;
        }}
        .resqx-kpi-label {{
            font-size: 0.78rem;
            text-transform: uppercase;
            letter-spacing: 0.06em;
            color: {THEME_COLORS['text_muted']};
            margin-bottom: 4px;
        }}
        .resqx-kpi-value {{
            font-size: 1.75rem;
            font-weight: 700;
            color: {THEME_COLORS['cyan']};
            line-height: 1.2;
        }}
        .resqx-kpi-sub {{
            font-size: 0.78rem;
            color: {THEME_COLORS['text_muted']};
            margin-top: 4px;
        }}
        .resqx-badge {{
            display: inline-block;
            padding: 3px 9px;
            border-radius: 999px;
            font-size: 0.75rem;
            font-weight: 700;
            letter-spacing: 0.04em;
        }}
        .badge-CRITICAL {{ background: rgba(255,59,92,0.22); color: #FF6B84; border: 1px solid #FF3B5C; }}
        .badge-HIGH {{ background: rgba(255,176,32,0.20); color: #FFC65C; border: 1px solid #FFB020; }}
        .badge-MEDIUM {{ background: rgba(0,229,255,0.16); color: #67EFFF; border: 1px solid #00E5FF; }}
        .badge-LOW {{ background: rgba(16,185,129,0.20); color: #5EEAD4; border: 1px solid #10B981; }}
        .badge-SIM {{ background: rgba(255,176,32,0.16); color: #FFD17A; border: 1px solid #FFB020; }}
        .resqx-banner {{
            background: rgba(0, 229, 255, 0.08);
            border-left: 4px solid {THEME_COLORS['cyan']};
            padding: 10px 14px;
            border-radius: 6px;
            margin-bottom: 14px;
            font-size: 0.9rem;
        }}
        .resqx-alert-red {{
            background: rgba(255, 59, 92, 0.14);
            border-left: 4px solid {THEME_COLORS['red']};
            padding: 10px 14px;
            border-radius: 6px;
            margin-bottom: 10px;
            font-size: 0.9rem;
        }}
        .resqx-alert-sim {{
            background: rgba(255, 176, 32, 0.12);
            border-left: 4px solid {THEME_COLORS['amber']};
            padding: 10px 14px;
            border-radius: 6px;
            margin-bottom: 14px;
            font-size: 0.88rem;
        }}
        </style>
        """,
        unsafe_allow_html=True,
    )


@st.cache_resource(show_spinner="Initializing AI Vision Agent...")
def get_cached_vision_agent() -> VisionAgent:
    """Cache VisionAgent and YOLOv8n model across Streamlit reruns."""
    agent = VisionAgent()
    agent.ensure_model()
    return agent


@st.cache_data(show_spinner=False)
def load_initial_demo_bundle() -> Dict[str, Any]:
    """Load and evaluate initial simulated scenarios once."""
    coordinator = MultiAgentCoordinator(vision_agent=VisionAgent(model_loader=lambda _: (None, "Demo preload")))
    incidents, teams, facilities, alloc = coordinator.build_demo_state()
    return {
        "incidents": incidents,
        "teams": teams,
        "facilities": facilities,
        "allocation": alloc,
    }


def init_session_state() -> None:
    """Initialize application state from validated simulated baseline."""
    if "incidents" not in st.session_state:
        bundle = load_initial_demo_bundle()
        st.session_state["incidents"] = bundle["incidents"]
        st.session_state["rescue_teams"] = bundle["teams"]
        st.session_state["facilities"] = bundle["facilities"]
        st.session_state["allocation_output"] = bundle["allocation"]
    if "vision_cache" not in st.session_state:
        st.session_state["vision_cache"] = {}
    if "last_vision_hash" not in st.session_state:
        st.session_state["last_vision_hash"] = None
    if "simulation_result" not in st.session_state:
        st.session_state["simulation_result"] = None
    if "active_disaster_filter" not in st.session_state:
        st.session_state["active_disaster_filter"] = "All"
    if "acknowledged_alert_ids" not in st.session_state:
        st.session_state["acknowledged_alert_ids"] = set()
    if "manual_alerts" not in st.session_state:
        st.session_state["manual_alerts"] = []
    if "chat_history" not in st.session_state:
        st.session_state["chat_history"] = [
            {
                "role": "assistant",
                "content": (
                    "Hello! I am the offline **RESQ-X Command Assistant**. "
                    "Ask me about incident priorities, rescue team assignments, active alerts, "
                    "NavIC location records, or What-If simulation impacts."
                ),
            }
        ]


def get_live_alerts() -> List[AlertRecord]:
    """Compute live alerts from current incidents, What-If state, and manual alerts."""
    engine = AlertEngine()
    return engine.evaluate_alerts(
        incidents=st.session_state["incidents"],
        simulation_result=st.session_state.get("simulation_result"),
        acknowledged_ids=st.session_state.get("acknowledged_alert_ids", set()),
        manual_alerts=st.session_state.get("manual_alerts", []),
    )


def get_coordinator() -> MultiAgentCoordinator:
    """Create coordinator wired to the cached VisionAgent."""
    return MultiAgentCoordinator(vision_agent=get_cached_vision_agent())


def recoordinate_state() -> None:
    """Re-run Agent 5 across all incidents in session state."""
    coordinator = get_coordinator()
    updated, alloc_out = coordinator.coordinate_rescue(
        st.session_state["incidents"],
        st.session_state["rescue_teams"],
    )
    st.session_state["incidents"] = updated
    st.session_state["allocation_output"] = alloc_out


def render_kpi_card(label: str, value: Any, subtext: str = "", accent: str = THEME_COLORS["cyan"]) -> None:
    """Render an accessible metric card."""
    st.markdown(
        f"""
        <div class="resqx-card">
            <div class="resqx-kpi-label">{label}</div>
            <div class="resqx-kpi-value" style="color:{accent};">{value}</div>
            <div class="resqx-kpi-sub">{subtext}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def priority_badge_html(priority: str) -> str:
    """Return text+color priority badge (never color-only)."""
    safe = priority if priority in PRIORITY_CATEGORIES else "LOW"
    return f'<span class="resqx-badge badge-{safe}">[{safe}]</span>'


def render_sidebar() -> str:
    """Render sidebar navigation and system status indicators."""
    with st.sidebar:
        st.markdown(f"## 🛰️ {APP_TITLE}")
        st.caption(f"{APP_SUBTITLE} (v{APP_VERSION})")
        st.markdown(
            '<div class="resqx-alert-sim"><b>DEMO MODE:</b> Sample scenarios, facilities, and NavIC feeds are <b>SIMULATED</b>.</div>',
            unsafe_allow_html=True,
        )

        live_alerts = get_live_alerts()
        unack_crit = sum(1 for a in live_alerts if not a.acknowledged and a.severity == "CRITICAL")
        unack_warn = sum(1 for a in live_alerts if not a.acknowledged and a.severity == "WARNING")
        if unack_crit > 0:
            st.markdown(
                f'<div class="resqx-alert-red">🚨 <b>ACTIVE ALERTS:</b> {unack_crit} Critical, {unack_warn} Warning</div>',
                unsafe_allow_html=True,
            )
        elif unack_warn > 0:
            st.markdown(
                f'<div class="resqx-alert-sim">⚠️ <b>ACTIVE ALERTS:</b> {unack_warn} Warning</div>',
                unsafe_allow_html=True,
            )

        page = st.radio(
            "Navigation Menu",
            options=[
                "1. Command Centre",
                "2. AI Image Analysis",
                "3. Agent Intelligence",
                "4. NavIC Location Intelligence",
                "5. Rescue Coordination Map",
                "6. What-If Simulator",
                "7. Reports & Export",
                "8. Alert Centre",
                "9. Command Chatbot",
            ],
            label_visibility="visible",
        )

        st.divider()
        st.selectbox(
            "Active Disaster Focus",
            options=["All", *SUPPORTED_DISASTERS],
            key="active_disaster_filter",
            help="Filter Command Centre metrics by disaster type.",
        )

        if st.button("Reset Demo Dataset", width="stretch", help="Restore initial simulated scenarios and rescue teams"):
            load_initial_demo_bundle.clear()
            for key in (
                "incidents",
                "rescue_teams",
                "facilities",
                "allocation_output",
                "simulation_result",
                "acknowledged_alert_ids",
                "manual_alerts",
                "chat_history",
            ):
                st.session_state.pop(key, None)
            init_session_state()
            st.rerun()

    return page


# ---------------------------------------------------------------------------
# PAGE 1: COMMAND CENTRE
# ---------------------------------------------------------------------------
def page_command_centre() -> None:
    st.title("Command Centre")
    st.markdown(
        '<div class="resqx-alert-sim"><b>SIMULATED OPERATIONS NOTICE:</b> All pre-loaded incidents, NavIC coordinates, hospitals, and rescue units below are <b>SIMULATED</b> demonstration records.</div>',
        unsafe_allow_html=True,
    )

    live_alerts = [a for a in get_live_alerts() if not a.acknowledged]
    if live_alerts:
        top_crit = [a for a in live_alerts if a.severity == "CRITICAL"]
        if top_crit:
            st.markdown(
                f'<div class="resqx-alert-red">🚨 <b>{len(top_crit)} CRITICAL ALERT(S) ACTIVE:</b> '
                f'{top_crit[0].title} — Open <b>8. Alert Centre</b> in the sidebar to inspect, preview dispatch, or acknowledge.</div>',
                unsafe_allow_html=True,
            )

    all_incidents: List[Dict[str, Any]] = st.session_state["incidents"]
    disaster_focus = st.session_state["active_disaster_filter"]
    incidents = (
        all_incidents
        if disaster_focus == "All"
        else [i for i in all_incidents if i["disaster_type"] == disaster_focus]
    )
    teams = st.session_state["rescue_teams"]
    avail_teams = sum(1 for t in teams if t.get("available", True))
    critical_count = sum(1 for i in incidents if i["priority"] == "CRITICAL")
    total_people = sum(int(i.get("detected_people", 0)) for i in incidents)
    unassigned_critical = sum(
        1 for i in incidents if i["priority"] in ("CRITICAL", "HIGH") and not i.get("assigned_rescue_team")
    )

    if unassigned_critical > 0:
        resp_status = "STRAINED"
        status_accent = THEME_COLORS["red"]
    elif critical_count > 0:
        resp_status = "HIGH ALERT"
        status_accent = THEME_COLORS["amber"]
    else:
        resp_status = "STABLE"
        status_accent = THEME_COLORS["green"]

    c1, c2, c3, c4, c5, c6 = st.columns(6)
    with c1:
        render_kpi_card("Reported Incidents", len(incidents), f"Scope: {disaster_focus}")
    with c2:
        render_kpi_card("Critical Incidents", critical_count, "Priority >= 75/100", THEME_COLORS["red"])
    with c3:
        render_kpi_card("People Detected", total_people, "Vision + Field Counts")
    with c4:
        render_kpi_card("Available Teams", f"{avail_teams}/{len(teams)}", "Active Response Units", THEME_COLORS["green"])
    with c5:
        render_kpi_card("Active Disaster", disaster_focus, "Flood / Quake / Cyclone")
    with c6:
        render_kpi_card("Response Status", resp_status, f"{unassigned_critical} high-risk unassigned", status_accent)

    if not incidents:
        st.info("No incidents match the selected disaster filter.")
        return

    col_left, col_right = st.columns([3, 2])

    with col_left:
        st.subheader("Incident Priority Ranking (0–100)")
        chart_df = pd.DataFrame(
            [
                {
                    "Incident": f"{i['incident_id']} [{i['priority']}]",
                    "Risk Score": i["risk_score"],
                    "Priority": i["priority"],
                    "Disaster": i["disaster_type"],
                    "Assigned Team": i.get("assigned_rescue_team") or "UNASSIGNED",
                }
                for i in sorted(incidents, key=lambda x: x["risk_score"])
            ]
        )
        color_map = {
            "CRITICAL": "#FF3B5C",
            "HIGH": "#FFB020",
            "MEDIUM": "#00E5FF",
            "LOW": "#10B981",
        }
        fig = px.bar(
            chart_df,
            x="Risk Score",
            y="Incident",
            color="Priority",
            orientation="h",
            color_discrete_map=color_map,
            hover_data=["Disaster", "Assigned Team"],
            text="Risk Score",
        )
        fig.update_layout(
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(13,27,46,0.65)",
            font_color="#F1F5F9",
            xaxis=dict(range=[0, 105], title="Explainable Risk Score (0–100)"),
            yaxis=dict(title=""),
            height=340,
            margin=dict(l=10, r=20, t=20, b=20),
        )
        fig.update_traces(texttemplate="%{text:.1f}", textposition="outside")
        st.plotly_chart(fig, width="stretch")

    with col_right:
        st.subheader("Disaster & Priority Breakdown")
        p_counts = pd.DataFrame(incidents).groupby("priority").size().reset_index(name="Count")
        fig2 = px.pie(
            p_counts,
            names="priority",
            values="Count",
            hole=0.52,
            color="priority",
            color_discrete_map=color_map,
        )
        fig2.update_layout(
            paper_bgcolor="rgba(0,0,0,0)",
            font_color="#F1F5F9",
            height=340,
            margin=dict(l=10, r=10, t=20, b=20),
        )
        st.plotly_chart(fig2, width="stretch")

    st.subheader("Recent Incident Activity & Rescue Assignments")
    table_rows = []
    for inc in sorted(incidents, key=lambda x: -x["risk_score"]):
        table_rows.append(
            {
                "Incident ID": inc["incident_id"],
                "Data Label": inc.get("data_source_label", "SIMULATED"),
                "Location": inc["title"],
                "Disaster": inc["disaster_type"],
                "Severity": f"{inc['severity']}/5 ({SEVERITY_LEVELS.get(inc['severity'], '')})",
                "People": inc["detected_people"],
                "Risk Score": inc["risk_score"],
                "Priority": f"[{inc['priority']}]",
                "Road Access": inc["road_accessibility"],
                "Positioning": inc["positioning_source"],
                "Assigned Rescue Team": inc.get("assigned_rescue_team") or "UNASSIGNED",
            }
        )
    st.dataframe(pd.DataFrame(table_rows), width="stretch", hide_index=True)


# ---------------------------------------------------------------------------
# PAGE 2: AI IMAGE ANALYSIS
# ---------------------------------------------------------------------------
def page_ai_image_analysis() -> None:
    st.title("AI Image Analysis (YOLOv8n Vision Agent)")
    st.markdown(
        '<div class="resqx-banner">Upload a disaster scene image (<b>JPG, JPEG, PNG</b>, max 10 MB). '
        "YOLOv8n detects people and vehicles in 2D frames. <b>Limitation:</b> It does NOT detect building "
        "structural damage and does NOT provide exact GPS locations of objects inside the image.</div>",
        unsafe_allow_html=True,
    )

    uploaded = st.file_uploader(
        "Upload Disaster Image (JPG, JPEG, or PNG)",
        type=["jpg", "jpeg", "png"],
        help="Images are validated for type and size, resized safely, and never executed.",
    )

    conf_thresh = st.slider(
        "Detection Confidence Threshold",
        min_value=0.15,
        max_value=0.80,
        value=0.25,
        step=0.05,
        help="Higher threshold reduces false positives; lower threshold captures distant objects.",
    )

    vision_result: Optional[VisionAnalysisResult] = None

    if uploaded is not None:
        raw_bytes = uploaded.getvalue()
        val = validate_image_upload(raw_bytes, uploaded.name, uploaded.type)
        if not val.is_valid:
            st.error(val.message)
            return

        img_hash = hashlib.sha256(raw_bytes + f":{conf_thresh:.2f}".encode("utf-8")).hexdigest()
        cache: Dict[str, VisionAnalysisResult] = st.session_state["vision_cache"]
        if img_hash in cache:
            vision_result = cache[img_hash]
        else:
            with st.spinner("Running cached YOLOv8n Vision Agent..."):
                agent = get_cached_vision_agent()
                vision_result = agent.analyze_image_bytes(raw_bytes, confidence_threshold=conf_thresh)
                cache[img_hash] = vision_result
        st.session_state["last_vision_hash"] = img_hash

        if not vision_result.model_available:
            st.warning(vision_result.error_message or "YOLO model unavailable; enter manual counts below if needed.")

        col_orig, col_ann = st.columns(2)
        with col_orig:
            st.subheader("Uploaded Image (Resized Safely)")
            if vision_result.processed_image is not None:
                st.image(
                    vision_result.processed_image,
                    caption=f"Original {vision_result.original_size} -> Processed {vision_result.processed_size}",
                    width="stretch",
                )
        with col_ann:
            st.subheader("Annotated Detections")
            if vision_result.annotated_image is not None:
                st.image(
                    vision_result.annotated_image,
                    caption=vision_result.summary,
                    width="stretch",
                )

        m1, m2, m3, m4 = st.columns(4)
        with m1:
            render_kpi_card("People Detected", vision_result.people_count, "Class: person", THEME_COLORS["red"])
        with m2:
            render_kpi_card("Vehicles Detected", vision_result.vehicle_count, "Car / Bus / Truck / Moto")
        with m3:
            render_kpi_card("Total Detections", len(vision_result.detections), f"Threshold >= {conf_thresh:.0%}")
        with m4:
            render_kpi_card(
                "Model Status",
                "ACTIVE" if vision_result.model_available else "FALLBACK",
                vision_result.model_name,
                THEME_COLORS["green"] if vision_result.model_available else THEME_COLORS["amber"],
            )

        st.info(vision_result.disclaimer)

        if vision_result.detections:
            st.subheader("Detection Confidence Breakdown")
            det_df = pd.DataFrame(
                [
                    {
                        "Object Class": d["label"],
                        "Confidence": f"{d['confidence']:.1%}",
                        "Bounding Box (px)": str(d["bbox"]),
                    }
                    for d in vision_result.detections
                ]
            )
            st.dataframe(det_df, width="stretch", hide_index=True)

    st.divider()
    st.subheader("Register & Evaluate Incident Through All 5 Agents")
    with st.form("submit_incident_form"):
        f1, f2, f3 = st.columns(3)
        with f1:
            inc_id = st.text_input("Incident ID", value=f"INC-USER-{len(st.session_state['incidents']) + 1:03d}")
            title = st.text_input("Sector / Location Name", value="Field Sector Incident Report")
            disaster_type = st.selectbox("Disaster Type", options=list(SUPPORTED_DISASTERS))
        with f2:
            severity = st.slider("Reported Severity (1=Low, 5=Critical)", min_value=1, max_value=5, value=4)
            urgency = st.selectbox("Reported Urgency", options=list(URGENCY_LEVELS), index=2)
            road_access = st.selectbox("Road Accessibility", options=list(ROAD_ACCESSIBILITY_STATES), index=1)
        with f3:
            default_people = vision_result.people_count if vision_result and vision_result.model_available else 15
            people_override = st.number_input(
                "Affected / Observed People Count",
                min_value=0,
                max_value=50000,
                value=int(default_people),
                help="Auto-filled from Vision Agent when available; editable for field verification.",
            )
            lat_input = st.number_input("Latitude (-90 to 90)", value=19.0760, format="%.6f")
            lon_input = st.number_input("Longitude (-180 to 180)", value=72.8777, format="%.6f")

        field_notes = st.text_area(
            "Field Report Notes",
            value="Waterlogging reported near main junction; citizens awaiting evacuation guidance.",
            max_chars=500,
        )
        submitted = st.form_submit_button("Run 5-Agent Evaluation & Assign Rescue Team", type="primary")

    if submitted:
        input_check = validate_incident_inputs(disaster_type, severity, urgency, road_access, int(people_override))
        if not input_check.is_valid:
            st.error(input_check.message)
            return

        coordinator = get_coordinator()
        ok, record, msg = coordinator.evaluate_incident(
            incident_id=sanitize_text(inc_id, 48),
            title=sanitize_text(title, 160),
            disaster_type=disaster_type,
            reported_severity=severity,
            urgency=urgency,
            road_accessibility=road_access,
            field_notes=field_notes,
            manual_coords=(lat_input, lon_input),
            vision_result=vision_result,
            manual_people_override=int(people_override),
            facilities=st.session_state["facilities"],
            data_source_label="USER_REPORTED",
        )
        if not ok or record is None:
            st.error(msg)
            return

        # Replace if same incident_id exists, else append
        existing = [i for i in st.session_state["incidents"] if i["incident_id"] != record["incident_id"]]
        existing.append(record)
        st.session_state["incidents"] = existing
        recoordinate_state()
        st.success(
            f"Incident {record['incident_id']} evaluated: Score {record['risk_score']:.1f}/100 [{record['priority']}]. "
            "Rescue coordination updated."
        )


# ---------------------------------------------------------------------------
# PAGE 3: AGENT INTELLIGENCE
# ---------------------------------------------------------------------------
def page_agent_intelligence() -> None:
    st.title("Explainable Multi-Agent Intelligence")
    st.markdown(
        '<div class="resqx-banner">Inspect how the five deterministic & AI agents collaborate: '
        "<b>Vision → Damage Assessment → NavIC Geospatial → Risk & Priority → Rescue Coordination</b>.</div>",
        unsafe_allow_html=True,
    )

    incidents = st.session_state["incidents"]
    if not incidents:
        st.info("No incidents available.")
        return

    selected_id = st.selectbox(
        "Select Incident to Inspect",
        options=[i["incident_id"] for i in incidents],
        format_func=lambda iid: next(
            (f"{x['incident_id']} — [{x['priority']}] {x['disaster_type']} ({x['risk_score']:.1f}/100)" for x in incidents if x["incident_id"] == iid),
            iid,
        ),
    )
    inc = next(i for i in incidents if i["incident_id"] == selected_id)
    outputs = inc.get("agent_outputs", {})

    st.markdown(
        f"### {inc['incident_id']}: {inc['title']} &nbsp; {priority_badge_html(inc['priority'])}",
        unsafe_allow_html=True,
    )

    tab1, tab2, tab3, tab4, tab5 = st.tabs(
        [
            "1. Vision Agent",
            "2. Damage Assessment",
            "3. NavIC Geospatial",
            "4. Risk & Priority",
            "5. Rescue Coordination",
        ]
    )

    with tab1:
        vis = outputs.get("vision", {})
        st.write(f"**Summary:** {vis.get('summary', 'N/A')}")
        st.write(f"**People Count:** {vis.get('people_count', inc['detected_people'])} | **Vehicles:** {vis.get('vehicle_count', inc.get('detected_vehicles', 0))}")
        st.info(vis.get("disclaimer", ""))

    with tab2:
        dmg = outputs.get("damage", {})
        st.write(f"**Assessed Severity:** {dmg.get('assessed_severity', inc['severity'])} / 5.0 ({dmg.get('severity_label', '')})")
        st.write(f"**Estimated Uncertainty Range:** `{dmg.get('severity_range', 'N/A')}` (±{dmg.get('uncertainty_margin', 0)})")
        st.write(f"**Explanation:** {dmg.get('explanation', '')}")
        st.warning(dmg.get("limitation_notice", ""))

    with tab3:
        nav = outputs.get("navic", {})
        coords = inc.get("coordinates", {})
        st.write(f"**Positioning Source:** `{nav.get('positioning_source', inc['positioning_source'])}` — Status: `{nav.get('positioning_status', '')}`")
        st.write(f"**Coordinates:** Lat `{coords.get('latitude')}`, Lon `{coords.get('longitude')}`, Altitude `{coords.get('altitude_m')}` m")
        st.write(f"**Timestamp UTC:** `{nav.get('timestamp_utc') or 'Not provided'}`")
        st.write(f"**Nearest Simulated Facility:** {nav.get('nearest_facility_name')} ({nav.get('nearest_facility_km')} km)")
        if nav.get("quality_metadata"):
            st.json(nav["quality_metadata"])

    with tab4:
        risk = outputs.get("risk", {})
        st.metric("Explainable Priority Score", f"{risk.get('risk_score', inc['risk_score']):.1f} / 100", f"Category: [{inc['priority']}]")
        st.write(f"**Reasoning:** {risk.get('explanation', '')}")
        factors = risk.get("factor_breakdown", [])
        if factors:
            fdf = pd.DataFrame(factors)
            st.dataframe(fdf, width="stretch", hide_index=True)
            fig = px.bar(
                fdf,
                x="points",
                y="factor",
                orientation="h",
                text="points",
                color="share_pct",
                color_continuous_scale=["#00E5FF", "#FFB020", "#FF3B5C"],
            )
            fig.update_layout(
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(13,27,46,0.65)",
                font_color="#F1F5F9",
                height=280,
                xaxis_title="Weighted Points Contributed",
                yaxis_title="",
            )
            st.plotly_chart(fig, width="stretch")

    with tab5:
        rsc = outputs.get("rescue", {})
        st.write(f"**Assignment Status:** `{rsc.get('status', 'UNASSIGNED')}`")
        st.write(f"**Assigned Team:** {inc.get('assigned_rescue_team') or 'UNASSIGNED'}")
        st.write(f"**Allocation Explanation:** {rsc.get('reason', 'Pending allocation.')}")
        st.success(f"**Recommended Response:** {inc.get('recommended_response', '')}")


# ---------------------------------------------------------------------------
# PAGE 4: NAVIC LOCATION INTELLIGENCE
# ---------------------------------------------------------------------------
def page_navic_location_intelligence() -> None:
    st.title("NavIC Location Intelligence")
    st.markdown(
        '<div class="resqx-alert-sim"><b>SOFTWARE-ONLY NAVIC ARCHITECTURE:</b> Demo readings below are '
        "<b>SIMULATED NAVIC DATA</b>. RESQ-X never fabricates satellite counts or live lock metrics. "
        "Use the external receiver JSON interface below to ingest genuine receiver-formatted coordinates.</div>",
        unsafe_allow_html=True,
    )

    st.markdown(
        "**Pipeline Architecture:** `NavIC-Compatible Receiver Interface` → `Input Parser` → "
        "`Coordinate Validation` → `Positioning Source Verification` → `Geospatial Processing` → `Incident Mapping`"
    )

    tab_sim, tab_ext, tab_man = st.tabs(
        [
            "Simulated NavIC Telemetry Table",
            "External NavIC Receiver Interface (JSON)",
            "Manual Coordinate Fallback",
        ]
    )

    with tab_sim:
        rows = []
        for inc in st.session_state["incidents"]:
            nav = inc.get("agent_outputs", {}).get("navic", {})
            c = inc.get("coordinates", {})
            rows.append(
                {
                    "Incident ID": inc["incident_id"],
                    "Data Label": "SIMULATED" if inc.get("is_simulated", True) else "USER_PROVIDED",
                    "Receiver ID": nav.get("receiver_id", ""),
                    "Positioning Source": inc.get("positioning_source", ""),
                    "Status": inc.get("positioning_status", ""),
                    "Latitude": c.get("latitude"),
                    "Longitude": c.get("longitude"),
                    "Altitude (m)": c.get("altitude_m"),
                    "Timestamp UTC": nav.get("timestamp_utc") or "N/A",
                    "India Region": "Yes" if c.get("in_india_region") else "Outside Advisory Window",
                }
            )
        st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)

    coordinator = get_coordinator()

    with tab_ext:
        st.caption("Paste a JSON packet from a NavIC-compatible receiver bridge (or test the template).")
        sample_rx = {
            "receiver_id": "NAVIC-L5S-EXT-01",
            "source_type": "NAVIC_RECEIVER_INPUT",
            "latitude": 13.0827,
            "longitude": 80.2707,
            "altitude_m": 14.5,
            "timestamp_utc": utc_timestamp_iso(),
            "quality_metadata": {
                "receiver_reported_mode": "USER_PROVIDED_METADATA"
            },
        }
        raw_json = st.text_area(
            "Receiver JSON Payload",
            value=json.dumps(sample_rx, indent=2),
            height=220,
        )
        if st.button("Validate & Process Receiver Payload", type="primary"):
            res = coordinator.navic_agent.process_receiver_payload(
                raw_json,
                facilities=st.session_state["facilities"],
                expect_external_receiver=True,
            )
            if not res.is_valid:
                st.error(res.validation_message)
            else:
                st.success(f"Validated: {res.validation_message}")
                st.json(
                    {
                        "receiver_id": res.receiver_id,
                        "positioning_source": res.positioning_source,
                        "positioning_status": res.positioning_status,
                        "latitude": res.latitude,
                        "longitude": res.longitude,
                        "altitude_m": res.altitude_m,
                        "timestamp_utc": res.timestamp_utc,
                        "in_india_region": res.in_india_region,
                        "nearest_simulated_facility": res.nearest_facility_name,
                        "nearest_facility_km": res.nearest_facility_km,
                        "preserved_quality_metadata": res.quality_metadata,
                    }
                )

    with tab_man:
        st.caption("Fallback manual coordinate validation when receiver hardware is unavailable.")
        mc1, mc2, mc3 = st.columns(3)
        with mc1:
            m_lat = st.number_input("Manual Latitude", value=22.5726, format="%.6f")
        with mc2:
            m_lon = st.number_input("Manual Longitude", value=88.3639, format="%.6f")
        with mc3:
            m_alt = st.text_input("Optional Altitude (m)", value="")
        if st.button("Validate Manual Coordinates"):
            res = coordinator.navic_agent.process_manual_coordinates(
                m_lat,
                m_lon,
                altitude_m=m_alt if m_alt.strip() else None,
                facilities=st.session_state["facilities"],
            )
            if not res.is_valid:
                st.error(res.validation_message)
            else:
                st.success(f"{res.validation_message} | Nearest simulated facility: {res.nearest_facility_name} ({res.nearest_facility_km} km)")


# ---------------------------------------------------------------------------
# PAGE 5: RESCUE COORDINATION MAP
# ---------------------------------------------------------------------------
def page_rescue_coordination_map() -> None:
    st.title("Rescue Coordination Map")
    st.markdown(
        '<div class="resqx-alert-sim"><b>SIMULATED GEO-FACILITIES NOTICE:</b> Rescue team bases, hospitals, '
        "relief centres, and road status links shown on this map are <b>SIMULATED</b> demonstration locations.</div>",
        unsafe_allow_html=True,
    )

    f1, f2, f3, f4, f5 = st.columns(5)
    with f1:
        f_disasters = st.multiselect("Disaster Type", options=list(SUPPORTED_DISASTERS), default=list(SUPPORTED_DISASTERS))
    with f2:
        f_priorities = st.multiselect("Priority", options=list(PRIORITY_CATEGORIES), default=list(PRIORITY_CATEGORIES))
    with f3:
        f_min_sev = st.slider("Minimum Severity", min_value=1, max_value=5, value=1)
    with f4:
        f_status = st.selectbox("Rescue Status", options=["All", "Assigned", "Unassigned"])
    with f5:
        show_roads = st.checkbox("Show Road Access Links", value=True)

    filtered = filter_incidents_for_map(
        st.session_state["incidents"],
        disaster_types=f_disasters,
        priorities=f_priorities,
        min_severity=f_min_sev,
        rescue_status=f_status,
    )

    fmap = build_rescue_map(
        incidents=filtered,
        rescue_teams=st.session_state["rescue_teams"],
        facilities=st.session_state["facilities"],
        show_roads=show_roads,
    )
    st_folium(fmap, width=None, height=520, returned_objects=[])

    st.subheader(f"Filtered Incident Details ({len(filtered)} shown)")
    if filtered:
        sel = st.selectbox(
            "Accessible Incident Detail Inspector",
            options=[i["incident_id"] for i in filtered],
            format_func=lambda iid: next(f"{x['incident_id']} [{x['priority']}] — {x['title']}" for x in filtered if x["incident_id"] == iid),
        )
        chosen = next(x for x in filtered if x["incident_id"] == sel)
        st.markdown(
            f"""
            <div class="resqx-card">
                <b>{chosen['incident_id']}</b> {priority_badge_html(chosen['priority'])} — {chosen['title']}<br>
                <b>Disaster:</b> {chosen['disaster_type']} | <b>Severity:</b> {chosen['severity']}/5 |
                <b>People:</b> {chosen['detected_people']} | <b>Risk Score:</b> {chosen['risk_score']:.1f}/100<br>
                <b>Road Access:</b> {chosen['road_accessibility']} |
                <b>Assigned Team:</b> {chosen.get('assigned_rescue_team') or 'UNASSIGNED'}<br>
                <b>Recommended Action:</b> {chosen['recommended_response']}
            </div>
            """,
            unsafe_allow_html=True,
        )


# ---------------------------------------------------------------------------
# PAGE 6: WHAT-IF SIMULATOR
# ---------------------------------------------------------------------------
def page_what_if_simulator() -> None:
    st.title("What-If Disaster Simulator")
    st.markdown(
        '<div class="resqx-banner">Modify disaster conditions below to test how RESQ-X recalculates '
        "risk scores, shifts incident priorities, reallocates rescue teams, and detects coverage shortages in real time.</div>",
        unsafe_allow_html=True,
    )

    incidents = st.session_state["incidents"]
    teams = st.session_state["rescue_teams"]

    with st.form("what_if_form"):
        c1, c2, c3 = st.columns(3)
        with c1:
            target_id = st.selectbox(
                "Target Scope",
                options=["ALL", *[i["incident_id"] for i in incidents]],
                help="Apply disaster condition changes to all incidents or a specific sector.",
            )
            severity_delta = st.slider("Severity Adjustment", min_value=-2, max_value=2, value=1)
        with c2:
            additional_people = st.number_input("Additional Affected People", min_value=0, max_value=200, value=15, step=5)
            road_override = st.selectbox(
                "Road Accessibility Override",
                options=["Keep Current", *ROAD_ACCESSIBILITY_STATES],
                index=4,  # Default demo stress: Blocked / Cut Off
            )
        with c3:
            urgency_override = st.selectbox(
                "Urgency Override",
                options=["Keep Current", *URGENCY_LEVELS],
            )
            reduce_teams = st.slider(
                "Reduce Available Rescue Teams By",
                min_value=0,
                max_value=max(0, len(teams)),
                value=1 if len(teams) > 1 else 0,
            )

        unavailable_ids = st.multiselect(
            "Mark Specific Rescue Teams Unavailable",
            options=[t["team_id"] for t in teams],
            format_func=lambda tid: next(f"{t['team_id']} — {t['name']}" for t in teams if t["team_id"] == tid),
        )

        btn_col1, btn_col2 = st.columns(2)
        with btn_col1:
            run_sim = st.form_submit_button("Run What-If Simulation", type="primary", width="stretch")
        with btn_col2:
            reset_sim = st.form_submit_button("Reset Simulation", width="stretch")

    if reset_sim:
        st.session_state["simulation_result"] = None
        st.success("Simulation reset to baseline operational plan.")
        return

    if run_sim:
        params = WhatIfParameters(
            target_incident_id=target_id,
            severity_delta=severity_delta,
            additional_people=int(additional_people),
            road_override=None if road_override == "Keep Current" else road_override,
            urgency_override=None if urgency_override == "Keep Current" else urgency_override,
            unavailable_team_ids=unavailable_ids,
            reduce_available_teams_by=reduce_teams,
        )
        simulator = WhatIfSimulator(coordinator=get_coordinator())
        st.session_state["simulation_result"] = simulator.run_simulation(
            baseline_incidents=incidents,
            baseline_teams=teams,
            facilities=st.session_state["facilities"],
            params=params,
        )

    sim_res = st.session_state.get("simulation_result")
    if not sim_res:
        st.info("Adjust parameters above and click **Run What-If Simulation** to compare Baseline vs What-If plans.")
        return

    summary = sim_res["summary"]
    warnings = sim_res["shortage_warnings"]

    for warn in warnings:
        st.markdown(f'<div class="resqx-alert-red">⚠️ {warn}</div>', unsafe_allow_html=True)

    k1, k2, k3, k4 = st.columns(4)
    with k1:
        render_kpi_card(
            "Available Teams",
            f"{summary['available_teams_before']} → {summary['available_teams_after']}",
            "Before vs After",
            THEME_COLORS["amber"] if summary["available_teams_after"] < summary["available_teams_before"] else THEME_COLORS["green"],
        )
    with k2:
        render_kpi_card(
            "Unassigned Incidents",
            f"{summary['unassigned_before']} → {summary['unassigned_after']}",
            f"Newly lost coverage: {len(summary['newly_unassigned_ids'])}",
            THEME_COLORS["red"] if summary["unassigned_after"] > summary["unassigned_before"] else THEME_COLORS["cyan"],
        )
    with k3:
        render_kpi_card(
            "Average Risk Score",
            f"{summary['avg_risk_before']:.1f} → {summary['avg_risk_after']:.1f}",
            f"Delta: {summary['avg_risk_delta']:+.1f} pts",
        )
    with k4:
        render_kpi_card(
            "Priority Shifts",
            summary["priority_changes_count"],
            "Incidents changing category",
            THEME_COLORS["amber"],
        )

    comp_df = pd.DataFrame(sim_res["comparisons"])

    st.subheader("Before vs After Risk Score Comparison")
    fig = go.Figure(
        data=[
            go.Bar(name="Baseline Score", x=comp_df["incident_id"], y=comp_df["before_risk_score"], marker_color="#00E5FF"),
            go.Bar(name="Simulated Score", x=comp_df["incident_id"], y=comp_df["after_risk_score"], marker_color="#FF3B5C"),
        ]
    )
    fig.update_layout(
        barmode="group",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(13,27,46,0.65)",
        font_color="#F1F5F9",
        yaxis=dict(range=[0, 105], title="Risk Score (0–100)"),
        height=340,
    )
    st.plotly_chart(fig, width="stretch")

    st.subheader("Detailed Plan Comparison & Change Explanations")
    display_df = comp_df[
        [
            "incident_id",
            "disaster_type",
            "before_risk_score",
            "after_risk_score",
            "risk_delta",
            "before_priority",
            "after_priority",
            "before_team",
            "after_team",
            "assignment_status_change",
            "change_reason",
        ]
    ].fillna("UNASSIGNED")
    st.dataframe(display_df, width="stretch", hide_index=True)


# ---------------------------------------------------------------------------
# PAGE 7: REPORTS & EXPORT
# ---------------------------------------------------------------------------
def page_reports_and_export() -> None:
    st.title("Reports & Export")
    st.markdown(
        '<div class="resqx-banner">Download validated operational reports with UTC timestamps, '
        "coordinate validation, formula-safe CSV cells, and explicit <b>SIMULATED / USER_REPORTED</b> source labels.</div>",
        unsafe_allow_html=True,
    )

    incidents = st.session_state["incidents"]
    alloc_out = st.session_state["allocation_output"]
    sim_res = st.session_state.get("simulation_result")

    ok_inc_csv, msg_inc_csv, inc_csv_bytes = build_incidents_csv(incidents)
    ok_alloc_csv, msg_alloc_csv, alloc_csv_bytes = build_allocations_csv(alloc_out.allocations)
    ok_geo, msg_geo, geo_bytes = build_incidents_geojson(incidents)

    c1, c2, c3 = st.columns(3)
    with c1:
        st.subheader("Incident Report CSV")
        if ok_inc_csv:
            st.download_button(
                "Download Incidents CSV",
                data=inc_csv_bytes,
                file_name="resqx_incidents_report.csv",
                mime="text/csv",
                width="stretch",
            )
        else:
            st.error(msg_inc_csv)

    with c2:
        st.subheader("Rescue Allocation CSV")
        if ok_alloc_csv:
            st.download_button(
                "Download Rescue Allocations CSV",
                data=alloc_csv_bytes,
                file_name="resqx_rescue_allocations.csv",
                mime="text/csv",
                width="stretch",
            )
        else:
            st.error(msg_alloc_csv)

    with c3:
        st.subheader("Incident GeoJSON")
        if ok_geo:
            st.download_button(
                "Download Incidents GeoJSON",
                data=geo_bytes,
                file_name="resqx_incidents.geojson",
                mime="application/geo+json",
                width="stretch",
            )
        else:
            st.error(msg_geo)

    st.divider()
    st.subheader("What-If Simulation Comparison Report")
    if sim_res:
        ok_sjson, msg_sjson, sjson_bytes = build_simulation_report_json(sim_res)
        ok_scsv, msg_scsv, scsv_bytes = build_simulation_report_csv(sim_res)
        sc1, sc2 = st.columns(2)
        with sc1:
            if ok_scsv:
                st.download_button(
                    "Download Simulation Comparison CSV",
                    data=scsv_bytes,
                    file_name="resqx_what_if_comparison.csv",
                    mime="text/csv",
                    width="stretch",
                )
            else:
                st.error(msg_scsv)
        with sc2:
            if ok_sjson:
                st.download_button(
                    "Download Simulation Comparison JSON",
                    data=sjson_bytes,
                    file_name="resqx_what_if_comparison.json",
                    mime="application/json",
                    width="stretch",
                )
            else:
                st.error(msg_sjson)
    else:
        st.info("Run a scenario in **6. What-If Simulator** first to unlock the Simulation Comparison export.")


# ---------------------------------------------------------------------------
# PAGE 8: ALERT CENTRE
# ---------------------------------------------------------------------------
def page_alert_centre() -> None:
    st.title("Alert & Dispatch Notification Centre")
    st.markdown(
        '<div class="resqx-alert-sim"><b>SIMULATED DISPATCH SYSTEM:</b> Alerts are automatically evaluated from live '
        "incident priorities, team shortages, road cutoffs, and What-If simulations. Dispatch previews are "
        "<b>SIMULATED</b> templates and are NOT transmitted via external SMS or emergency radio networks.</div>",
        unsafe_allow_html=True,
    )

    engine = AlertEngine()
    alerts = get_live_alerts()
    unack_crit = sum(1 for a in alerts if not a.acknowledged and a.severity == "CRITICAL")
    unack_warn = sum(1 for a in alerts if not a.acknowledged and a.severity == "WARNING")
    ack_count = sum(1 for a in alerts if a.acknowledged)

    k1, k2, k3, k4 = st.columns(4)
    with k1:
        render_kpi_card("Total Alerts", len(alerts), "Auto + Operator Logged")
    with k2:
        render_kpi_card("Active Critical", unack_crit, "Immediate Attention", THEME_COLORS["red"])
    with k3:
        render_kpi_card("Active Warnings", unack_warn, "Access / Exposure Risks", THEME_COLORS["amber"])
    with k4:
        render_kpi_card("Acknowledged", ack_count, "Cleared by Operator", THEME_COLORS["green"])

    col_f1, col_f2, col_f3 = st.columns([2, 2, 2])
    with col_f1:
        sev_filter = st.multiselect(
            "Filter by Severity",
            options=["CRITICAL", "WARNING", "INFO"],
            default=["CRITICAL", "WARNING", "INFO"],
        )
    with col_f2:
        ack_filter = st.selectbox("Filter by Status", options=["Active Only", "All Alerts", "Acknowledged Only"])
    with col_f3:
        st.write("")
        if st.button("Acknowledge All Active Alerts", width="stretch"):
            ack_set = set(st.session_state.get("acknowledged_alert_ids", set()))
            for a in alerts:
                ack_set.add(a.alert_id)
            st.session_state["acknowledged_alert_ids"] = ack_set
            st.rerun()

    filtered_alerts = []
    for a in alerts:
        if a.severity not in sev_filter:
            continue
        if ack_filter == "Active Only" and a.acknowledged:
            continue
        if ack_filter == "Acknowledged Only" and not a.acknowledged:
            continue
        filtered_alerts.append(a)

    if not filtered_alerts:
        st.success("No alerts match the selected filters.")
    else:
        for alert in filtered_alerts:
            css_cls = "resqx-alert-red" if alert.severity == "CRITICAL" and not alert.acknowledged else "resqx-card"
            status_tag = "ACKNOWLEDGED" if alert.acknowledged else "ACTIVE"
            st.markdown(
                f"""
                <div class="{css_cls}">
                    <b>[{alert.severity}] [{status_tag}] {alert.title}</b><br>
                    <span>{alert.message}</span><br>
                    <small><b>Recommended Action:</b> {alert.recommended_action} | <b>Source:</b> {alert.data_source_label} | <b>UTC:</b> {alert.timestamp_utc}</small>
                </div>
                """,
                unsafe_allow_html=True,
            )
            ac1, ac2 = st.columns([1, 4])
            with ac1:
                if not alert.acknowledged:
                    if st.button(f"Acknowledge {alert.alert_id}", key=f"ack_{alert.alert_id}", width="stretch"):
                        st.session_state["acknowledged_alert_ids"].add(alert.alert_id)
                        st.rerun()
            with ac2:
                with st.expander(f"Simulated Dispatch Template ({alert.alert_id})"):
                    st.code(engine.build_dispatch_preview(alert), language="text")

    st.divider()
    col_add, col_exp = st.columns(2)
    with col_add:
        st.subheader("Log Operator Field Alert (SIMULATED)")
        with st.form("manual_alert_form"):
            inc_opts = ["GENERAL", *[i["incident_id"] for i in st.session_state["incidents"]]]
            m_inc = st.selectbox("Related Incident", options=inc_opts)
            m_sev = st.selectbox("Alert Severity", options=["CRITICAL", "WARNING", "INFO"])
            m_title = st.text_input("Alert Headline", value="Flash Surge Advisory — Low-Lying Ward")
            m_msg = st.text_area("Alert Details", value="Simulated field advisory issued for staging readiness.", max_chars=350)
            m_act = st.text_input("Recommended Action", value="Alert local relief shelter and standby boat team.")
            create_btn = st.form_submit_button("Create Simulated Alert", type="primary", width="stretch")

        if create_btn:
            cnt = len(st.session_state["manual_alerts"]) + 1
            new_alert = engine.create_manual_alert(m_inc, m_sev, m_title, m_msg, m_act, counter=cnt)
            st.session_state["manual_alerts"].append(new_alert)
            st.success(f"Created alert {new_alert.alert_id}.")
            st.rerun()

    with col_exp:
        st.subheader("Export Alert Log")
        st.write("Download the current evaluated and operator-logged alerts as a validated CSV file.")
        if alerts:
            csv_data = engine.export_alerts_csv(alerts)
            st.download_button(
                "Download Alert Log CSV",
                data=csv_data,
                file_name="resqx_alerts_log.csv",
                mime="text/csv",
                width="stretch",
            )


# ---------------------------------------------------------------------------
# PAGE 9: COMMAND CHATBOT
# ---------------------------------------------------------------------------
def page_command_chatbot() -> None:
    st.title("RESQ-X Command Assistant (Offline)")
    st.markdown(
        '<div class="resqx-banner"><b>GROUNDED OFFLINE ASSISTANT:</b> This chatbot runs 100% locally without paid APIs '
        "or external LLMs. It reads live RESQ-X incidents, 5-agent outputs, alerts, rescue teams, and What-If simulation state directly.</div>",
        unsafe_allow_html=True,
    )

    bot = RESQChatbotAgent()
    live_alerts = get_live_alerts()

    st.caption("Quick Operational Prompts (click any to ask):")
    q_cols = st.columns(3)
    selected_quick: Optional[str] = None
    for idx, prompt_text in enumerate(bot.SUGGESTED_PROMPTS):
        with q_cols[idx % 3]:
            if st.button(prompt_text, key=f"quick_prompt_{idx}", width="stretch"):
                selected_quick = prompt_text

    if st.button("Clear Conversation History"):
        st.session_state["chat_history"] = [
            {
                "role": "assistant",
                "content": "Conversation cleared. Ask me anything about the current RESQ-X operational state.",
            }
        ]
        st.rerun()

    for msg in st.session_state["chat_history"]:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])

    typed_prompt = st.chat_input("Ask RESQ-X Assistant (e.g., 'Tell me about INC-2026-002' or 'Which teams are free?')")
    active_query = selected_quick or typed_prompt

    if active_query:
        clean_q = sanitize_text(active_query, 400)
        st.session_state["chat_history"].append({"role": "user", "content": clean_q})
        reply = bot.answer(
            user_query=clean_q,
            incidents=st.session_state["incidents"],
            rescue_teams=st.session_state["rescue_teams"],
            alerts=live_alerts,
            simulation_result=st.session_state.get("simulation_result"),
        )
        st.session_state["chat_history"].append({"role": "assistant", "content": reply})
        st.rerun()


def main() -> None:
    inject_custom_css()
    init_session_state()
    page = render_sidebar()

    if page.startswith("1."):
        page_command_centre()
    elif page.startswith("2."):
        page_ai_image_analysis()
    elif page.startswith("3."):
        page_agent_intelligence()
    elif page.startswith("4."):
        page_navic_location_intelligence()
    elif page.startswith("5."):
        page_rescue_coordination_map()
    elif page.startswith("6."):
        page_what_if_simulator()
    elif page.startswith("7."):
        page_reports_and_export()
    elif page.startswith("8."):
        page_alert_centre()
    elif page.startswith("9."):
        page_command_chatbot()


if __name__ == "__main__":
    main()
