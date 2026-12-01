"""End-to-end integration tests for 5-agent pipeline and CSV/GeoJSON exports."""

from __future__ import annotations

import io
import json

from PIL import Image

from agents.vision_agent import VisionAgent
from engine.coordinator import MultiAgentCoordinator
from engine.simulator import WhatIfParameters, WhatIfSimulator
from utils.export_utils import (
    build_allocations_csv,
    build_incidents_csv,
    build_incidents_geojson,
    build_simulation_report_csv,
    build_simulation_report_json,
)
from utils.map_utils import build_rescue_map, filter_incidents_for_map


def _sample_jpg_bytes() -> bytes:
    img = Image.new("RGB", (400, 300), color=(40, 80, 120))
    buf = io.BytesIO()
    img.save(buf, format="JPEG")
    return buf.getvalue()


def test_full_image_to_risk_to_rescue_to_export_pipeline() -> None:
    class MockYOLO:
        def predict(self, source, conf=0.25, verbose=False):
            return [
                {"label": "person", "confidence": 0.92, "bbox": [10, 10, 50, 90]},
                {"label": "person", "confidence": 0.88, "bbox": [60, 15, 95, 95]},
                {"label": "bus", "confidence": 0.81, "bbox": [120, 40, 260, 140]},
            ]

    coordinator = MultiAgentCoordinator(vision_agent=VisionAgent(model=MockYOLO()))
    demo_incidents, teams, facilities, _ = coordinator.build_demo_state()

    ok, new_inc, msg = coordinator.evaluate_incident(
        incident_id="INC-INT-999",
        title="Integration Test Sector",
        disaster_type="Flood",
        reported_severity=5,
        urgency="Immediate",
        road_accessibility="Blocked / Cut Off",
        field_notes="Residents trapped near submerged bus route.",
        manual_coords=(19.0760, 72.8777),
        image_bytes=_sample_jpg_bytes(),
        facilities=facilities,
        data_source_label="USER_REPORTED",
    )
    assert ok, msg
    assert new_inc is not None
    assert new_inc["detected_people"] == 2
    assert new_inc["detected_vehicles"] == 1
    assert new_inc["priority"] in ("CRITICAL", "HIGH")

    all_incidents = demo_incidents + [new_inc]
    coordinated, alloc_out = coordinator.coordinate_rescue(all_incidents, teams)
    assert len(coordinated) == len(all_incidents)

    # Validate exports
    ok_csv, _, csv_bytes = build_incidents_csv(coordinated)
    assert ok_csv
    csv_text = csv_bytes.decode("utf-8")
    assert "INC-INT-999" in csv_text
    assert "data_source_label" in csv_text

    ok_acsv, _, alloc_bytes = build_allocations_csv(alloc_out.allocations)
    assert ok_acsv
    assert "assignment_status" in alloc_bytes.decode("utf-8")

    ok_geo, _, geo_bytes = build_incidents_geojson(coordinated)
    assert ok_geo
    geo_obj = json.loads(geo_bytes.decode("utf-8"))
    assert geo_obj["type"] == "FeatureCollection"
    assert len(geo_obj["features"]) == len(coordinated)

    # Simulation + simulation report export
    sim = WhatIfSimulator(coordinator=coordinator).run_simulation(
        coordinated,
        teams,
        facilities,
        WhatIfParameters(severity_delta=1, reduce_available_teams_by=1),
    )
    ok_sjson, _, sjson_bytes = build_simulation_report_json(sim)
    ok_scsv, _, scsv_bytes = build_simulation_report_csv(sim)
    assert ok_sjson and "comparisons" in sjson_bytes.decode("utf-8")
    assert ok_scsv and "before_risk_score" in scsv_bytes.decode("utf-8")

    # Map filtering & Folium build verification
    floods = filter_incidents_for_map(coordinated, disaster_types=["Flood"])
    assert all(i["disaster_type"] == "Flood" for i in floods)
    fmap = build_rescue_map(floods, teams, facilities)
    html_out = fmap.get_root().render()
    assert "INC-" in html_out

