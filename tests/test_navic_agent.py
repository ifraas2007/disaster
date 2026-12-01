"""Tests for coordinate validation and NavIC receiver payload parsing."""

from __future__ import annotations

import json

from agents.navic_agent import NavICAgent
from config import POSITION_SOURCE_MANUAL, POSITION_SOURCE_RECEIVER, POSITION_SOURCE_SIMULATED
from utils.validators import validate_coordinates


def test_coordinate_validation_bounds() -> None:
    valid_india = validate_coordinates(28.6139, 77.2090)
    assert valid_india.is_valid
    assert valid_india.sanitized_value["in_india_region"] is True

    bad_lat = validate_coordinates(95.0, 77.0)
    assert not bad_lat.is_valid

    bad_lon = validate_coordinates(20.0, -185.0)
    assert not bad_lon.is_valid

    nan_coord = validate_coordinates(float("nan"), 77.0)
    assert not nan_coord.is_valid


def test_navic_parser_simulated_and_external_payloads() -> None:
    agent = NavICAgent()
    facilities = [{"name": "Sim Relief Hub", "latitude": 13.09, "longitude": 80.28}]

    sim_payload = {
        "receiver_id": "SIM-NAVIC-01",
        "source_type": POSITION_SOURCE_SIMULATED,
        "latitude": 13.0827,
        "longitude": 80.2707,
        "altitude_m": 12.0,
        "timestamp_utc": "2026-12-01T04:00:00Z",
        "quality_metadata": {"fix_status": "SIMULATED_3D_FIX"},
    }
    sim_res = agent.process_receiver_payload(sim_payload, facilities=facilities)
    assert sim_res.is_valid
    assert sim_res.is_simulated is True
    assert sim_res.positioning_source == POSITION_SOURCE_SIMULATED
    assert sim_res.nearest_facility_name == "Sim Relief Hub"
    assert sim_res.nearest_facility_km is not None

    ext_json = json.dumps(
        {
            "receiver_id": "HW-NAVIC-RX9",
            "source_type": POSITION_SOURCE_RECEIVER,
            "latitude": 19.076,
            "longitude": 72.8777,
        }
    )
    ext_res = agent.process_receiver_payload(ext_json, facilities=facilities, expect_external_receiver=True)
    assert ext_res.is_valid
    assert ext_res.is_simulated is False
    assert ext_res.positioning_source == POSITION_SOURCE_RECEIVER
    # Never fabricate missing metadata
    assert ext_res.altitude_m is None
    assert ext_res.timestamp_utc is None
    assert ext_res.quality_metadata == {}


def test_navic_manual_fallback_and_bad_json() -> None:
    agent = NavICAgent()
    bad_res = agent.process_receiver_payload("{bad json")
    assert not bad_res.is_valid
    assert bad_res.positioning_status == "PARSE_ERROR"

    man_res = agent.process_manual_coordinates(22.5726, 88.3639)
    assert man_res.is_valid
    assert man_res.positioning_source == POSITION_SOURCE_MANUAL
