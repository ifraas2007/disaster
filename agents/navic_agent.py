"""Agent 3: Geospatial & NavIC Location Intelligence Agent."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple, Union

from config import (
    POSITION_SOURCE_MANUAL,
    POSITION_SOURCE_RECEIVER,
    POSITION_SOURCE_SIMULATED,
)
from utils.validators import sanitize_text, validate_coordinates, validate_numeric_range


def haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Compute great-circle distance in kilometers between two WGS84 points."""
    r = 6371.0
    phi1, phi2 = math.radians(lat1), math.radians(lat2)
    d_phi = math.radians(lat2 - lat1)
    d_lambda = math.radians(lon2 - lon1)
    a = math.sin(d_phi / 2.0) ** 2 + math.cos(phi1) * math.cos(phi2) * math.sin(d_lambda / 2.0) ** 2
    return round(2.0 * r * math.atan2(math.sqrt(a), math.sqrt(1.0 - a)), 2)


@dataclass
class NavICLocationResult:
    """Validated location record produced by the NavIC Geospatial pipeline."""

    is_valid: bool
    latitude: Optional[float]
    longitude: Optional[float]
    altitude_m: Optional[float]
    timestamp_utc: Optional[str]
    receiver_id: str
    positioning_source: str
    positioning_status: str
    is_simulated: bool
    in_india_region: bool
    quality_metadata: Dict[str, Any] = field(default_factory=dict)
    nearest_facility_name: Optional[str] = None
    nearest_facility_km: Optional[float] = None
    validation_message: str = ""


class NavICAgent:
    """Agent 3: NavIC-ready location ingestion, validation, and geospatial processing.

    Pipeline:
        1. NavIC-compatible receiver interface / manual fallback
        2. Input parser
        3. Coordinate validation
        4. Positioning source verification
        5. Geospatial processing (nearest simulated facility lookup)
    """

    def parse_receiver_input(
        self,
        raw_payload: Union[str, Dict[str, Any]],
    ) -> Tuple[bool, Dict[str, Any], str]:
        """Parse JSON string or dict from a NavIC-compatible receiver interface."""
        if isinstance(raw_payload, str):
            try:
                parsed = json.loads(raw_payload)
            except json.JSONDecodeError:
                return False, {}, "Invalid receiver JSON payload. Check JSON syntax."
        elif isinstance(raw_payload, dict):
            parsed = dict(raw_payload)
        else:
            return False, {}, "Receiver input must be a JSON object or dictionary."

        if not isinstance(parsed, dict):
            return False, {}, "Receiver payload root must be a JSON object."

        return True, parsed, "Receiver payload parsed."

    def process_receiver_payload(
        self,
        raw_payload: Union[str, Dict[str, Any]],
        facilities: Optional[List[Dict[str, Any]]] = None,
        expect_external_receiver: bool = False,
    ) -> NavICLocationResult:
        """Run full NavIC receiver ingestion -> validation -> geospatial processing."""
        parsed_ok, data, parse_msg = self.parse_receiver_input(raw_payload)
        if not parsed_ok:
            return NavICLocationResult(
                is_valid=False,
                latitude=None,
                longitude=None,
                altitude_m=None,
                timestamp_utc=None,
                receiver_id="UNKNOWN",
                positioning_source="INVALID",
                positioning_status="PARSE_ERROR",
                is_simulated=not expect_external_receiver,
                in_india_region=False,
                validation_message=parse_msg,
            )

        coord_check = validate_coordinates(data.get("latitude"), data.get("longitude"))
        if not coord_check.is_valid:
            return NavICLocationResult(
                is_valid=False,
                latitude=None,
                longitude=None,
                altitude_m=None,
                timestamp_utc=None,
                receiver_id=sanitize_text(data.get("receiver_id", "UNKNOWN"), 64),
                positioning_source="INVALID",
                positioning_status="COORDINATE_VALIDATION_FAILED",
                is_simulated=True,
                in_india_region=False,
                validation_message=coord_check.message,
            )

        lat = coord_check.sanitized_value["latitude"]
        lon = coord_check.sanitized_value["longitude"]
        in_india = coord_check.sanitized_value["in_india_region"]

        # Optional altitude validation (never fabricated if omitted)
        alt_val: Optional[float] = None
        if data.get("altitude_m") is not None and data.get("altitude_m") != "":
            alt_check = validate_numeric_range(data.get("altitude_m"), "Altitude (m)", -500.0, 12000.0)
            if not alt_check.is_valid:
                return NavICLocationResult(
                    is_valid=False,
                    latitude=None,
                    longitude=None,
                    altitude_m=None,
                    timestamp_utc=None,
                    receiver_id=sanitize_text(data.get("receiver_id", "UNKNOWN"), 64),
                    positioning_source="INVALID",
                    positioning_status="ALTITUDE_VALIDATION_FAILED",
                    is_simulated=True,
                    in_india_region=in_india,
                    validation_message=alt_check.message,
                )
            alt_val = round(alt_check.sanitized_value, 2)

        raw_source = sanitize_text(data.get("source_type", ""), 48).upper()
        if expect_external_receiver or raw_source == POSITION_SOURCE_RECEIVER:
            source = POSITION_SOURCE_RECEIVER
            is_sim = False
            status = "EXTERNAL_RECEIVER_PARSED (UNVERIFIED HARDWARE)"
        elif raw_source == POSITION_SOURCE_MANUAL:
            source = POSITION_SOURCE_MANUAL
            is_sim = False
            status = "MANUAL_COORDINATES_VALIDATED"
        else:
            source = POSITION_SOURCE_SIMULATED
            is_sim = True
            status = "SIMULATED_NAVIC_DATA"

        receiver_id = sanitize_text(data.get("receiver_id") or ("EXT-RX" if not is_sim else "SIM-NAVIC-RX"), 64)

        # Preserve timestamp and quality metadata ONLY if provided; never fabricate
        timestamp_utc = sanitize_text(data.get("timestamp_utc"), 64) or None
        raw_quality = data.get("quality_metadata")
        preserved_quality: Dict[str, Any] = {}
        if isinstance(raw_quality, dict):
            for k, v in raw_quality.items():
                preserved_quality[sanitize_text(k, 48)] = sanitize_text(v, 120) if isinstance(v, str) else v

        nearest_name, nearest_km = self._nearest_facility(lat, lon, facilities or [])

        return NavICLocationResult(
            is_valid=True,
            latitude=lat,
            longitude=lon,
            altitude_m=alt_val,
            timestamp_utc=timestamp_utc,
            receiver_id=receiver_id,
            positioning_source=source,
            positioning_status=status,
            is_simulated=is_sim,
            in_india_region=in_india,
            quality_metadata=preserved_quality,
            nearest_facility_name=nearest_name,
            nearest_facility_km=nearest_km,
            validation_message=coord_check.message,
        )

    def process_manual_coordinates(
        self,
        latitude: Any,
        longitude: Any,
        altitude_m: Optional[Any] = None,
        facilities: Optional[List[Dict[str, Any]]] = None,
    ) -> NavICLocationResult:
        """Fallback manual coordinate entry using the same validation pipeline."""
        payload: Dict[str, Any] = {
            "receiver_id": "MANUAL-ENTRY",
            "source_type": POSITION_SOURCE_MANUAL,
            "latitude": latitude,
            "longitude": longitude,
        }
        if altitude_m is not None and altitude_m != "":
            payload["altitude_m"] = altitude_m
        return self.process_receiver_payload(payload, facilities=facilities, expect_external_receiver=False)

    @staticmethod
    def _nearest_facility(
        lat: float,
        lon: float,
        facilities: List[Dict[str, Any]],
    ) -> Tuple[Optional[str], Optional[float]]:
        """Find nearest simulated hospital or relief centre using Haversine distance."""
        if not facilities:
            return None, None
        best_name: Optional[str] = None
        best_dist: Optional[float] = None
        for fac in facilities:
            f_lat = fac.get("latitude")
            f_lon = fac.get("longitude")
            if f_lat is None or f_lon is None:
                continue
            dist = haversine_km(lat, lon, float(f_lat), float(f_lon))
            if best_dist is None or dist < best_dist:
                best_dist = dist
                best_name = str(fac.get("name", "Simulated Facility"))
        return best_name, best_dist
