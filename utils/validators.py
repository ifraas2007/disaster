"""Security and input validation utilities for RESQ-X."""

from __future__ import annotations

import io
import math
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

from PIL import Image, UnidentifiedImageError

from config import (
    ALLOWED_IMAGE_EXTENSIONS,
    ALLOWED_IMAGE_MIMES,
    INDIA_ADVISORY_BOUNDS,
    MAX_IMAGE_SIZE_BYTES,
    MAX_LATITUDE,
    MAX_LONGITUDE,
    MIN_LATITUDE,
    MIN_LONGITUDE,
    ROAD_ACCESSIBILITY_STATES,
    SUPPORTED_DISASTERS,
    URGENCY_LEVELS,
)

# Restrict safe image formats recognized by Pillow
_ALLOWED_PIL_FORMATS = {"JPEG", "PNG"}
_CSV_FORMULA_PREFIXES = ("=", "+", "-", "@", "\t", "\r")


@dataclass(frozen=True)
class ValidationResult:
    """Structured validation outcome without exposing internal exceptions."""

    is_valid: bool
    message: str
    sanitized_value: Any = None


def sanitize_filename(filename: str) -> str:
    """Return a safe single-segment filename without traversal characters."""
    base = Path(filename or "upload.jpg").name
    cleaned = re.sub(r"[^A-Za-z0-9._-]", "_", base).strip("._")
    return cleaned or "uploaded_image.jpg"


def sanitize_text(text: Any, max_length: int = 500) -> str:
    """Strip control characters and limit length for safe UI/export handling."""
    if text is None:
        return ""
    raw = str(text)
    cleaned = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]", " ", raw).strip()
    return cleaned[:max_length]


def sanitize_csv_cell(value: Any) -> Any:
    """Prevent CSV formula injection in spreadsheet software."""
    if isinstance(value, str) and value and value[0] in _CSV_FORMULA_PREFIXES:
        return f"'{value}"
    return value


def validate_image_upload(
    file_bytes: bytes,
    filename: str,
    mime_type: Optional[str] = None,
    max_bytes: int = MAX_IMAGE_SIZE_BYTES,
) -> ValidationResult:
    """Validate uploaded image extension, MIME type, size, and binary integrity.

    Never executes uploaded content; verifies actual raster decoding via Pillow.
    """
    if not file_bytes:
        return ValidationResult(False, "Uploaded file is empty. Please upload a valid JPG or PNG image.")

    if len(file_bytes) > max_bytes:
        max_mb = max_bytes / (1024 * 1024)
        return ValidationResult(
            False,
            f"File exceeds maximum allowed size of {max_mb:.1f} MB.",
        )

    safe_name = sanitize_filename(filename)
    ext = Path(safe_name).suffix.lower()
    if ext not in ALLOWED_IMAGE_EXTENSIONS:
        return ValidationResult(
            False,
            "Unsupported file extension. Only .jpg, .jpeg, and .png images are permitted.",
        )

    if mime_type is not None and mime_type.lower() not in ALLOWED_IMAGE_MIMES:
        return ValidationResult(
            False,
            "Unsupported MIME type. Only image/jpeg and image/png are accepted.",
        )

    try:
        with Image.open(io.BytesIO(file_bytes)) as img:
            img_format = (img.format or "").upper()
            img.verify()
        if img_format not in _ALLOWED_PIL_FORMATS:
            return ValidationResult(
                False,
                "Invalid image contents. File header does not match a valid JPEG or PNG image.",
            )
    except (UnidentifiedImageError, OSError, ValueError):
        return ValidationResult(
            False,
            "Unable to decode image safely. Please provide a valid, non-corrupted JPG or PNG file.",
        )

    return ValidationResult(
        True,
        "Image validated successfully.",
        sanitized_value={"filename": safe_name, "format": img_format, "size_bytes": len(file_bytes)},
    )


def validate_numeric_range(
    value: Any,
    name: str,
    min_value: float,
    max_value: float,
    allow_none: bool = False,
) -> ValidationResult:
    """Validate finite numeric value within [min_value, max_value]."""
    if value is None:
        if allow_none:
            return ValidationResult(True, f"{name} omitted.", sanitized_value=None)
        return ValidationResult(False, f"{name} is required.")

    if isinstance(value, bool):
        return ValidationResult(False, f"{name} must be a valid number, not a boolean.")

    try:
        numeric = float(value)
    except (TypeError, ValueError):
        return ValidationResult(False, f"{name} must be a valid number.")

    if not math.isfinite(numeric):
        return ValidationResult(False, f"{name} must be a finite number.")

    if numeric < min_value or numeric > max_value:
        return ValidationResult(
            False,
            f"{name} must be between {min_value} and {max_value}.",
        )

    return ValidationResult(True, f"{name} is valid.", sanitized_value=numeric)


def validate_coordinates(latitude: Any, longitude: Any) -> ValidationResult:
    """Validate WGS84 latitude/longitude bounds and provide India advisory flag."""
    lat_check = validate_numeric_range(latitude, "Latitude", MIN_LATITUDE, MAX_LATITUDE)
    if not lat_check.is_valid:
        return lat_check

    lon_check = validate_numeric_range(longitude, "Longitude", MIN_LONGITUDE, MAX_LONGITUDE)
    if not lon_check.is_valid:
        return lon_check

    lat = lat_check.sanitized_value
    lon = lon_check.sanitized_value
    in_india_window = (
        INDIA_ADVISORY_BOUNDS["min_lat"] <= lat <= INDIA_ADVISORY_BOUNDS["max_lat"]
        and INDIA_ADVISORY_BOUNDS["min_lon"] <= lon <= INDIA_ADVISORY_BOUNDS["max_lon"]
    )
    msg = "Coordinates validated (within India regional coverage window)."
    if not in_india_window:
        msg = "Coordinates valid globally, but outside standard India regional bounds (6°N–38.5°N, 68°E–98°E)."

    return ValidationResult(
        True,
        msg,
        sanitized_value={
            "latitude": round(lat, 6),
            "longitude": round(lon, 6),
            "in_india_region": in_india_window,
        },
    )


def validate_incident_inputs(
    disaster_type: str,
    severity: int,
    urgency: str,
    road_accessibility: str,
    people_count: int,
) -> ValidationResult:
    """Validate structured field-report parameters."""
    if disaster_type not in SUPPORTED_DISASTERS:
        return ValidationResult(False, f"Disaster type must be one of {SUPPORTED_DISASTERS}.")

    sev_check = validate_numeric_range(severity, "Severity", 1, 5)
    if not sev_check.is_valid:
        return sev_check

    if urgency not in URGENCY_LEVELS:
        return ValidationResult(False, f"Urgency must be one of {URGENCY_LEVELS}.")

    if road_accessibility not in ROAD_ACCESSIBILITY_STATES:
        return ValidationResult(False, f"Road accessibility must be one of {ROAD_ACCESSIBILITY_STATES}.")

    ppl_check = validate_numeric_range(people_count, "Affected people count", 0, 100000)
    if not ppl_check.is_valid:
        return ppl_check

    return ValidationResult(
        True,
        "Incident inputs validated.",
        sanitized_value={
            "disaster_type": disaster_type,
            "severity": int(round(sev_check.sanitized_value)),
            "urgency": urgency,
            "road_accessibility": road_accessibility,
            "people_count": int(round(ppl_check.sanitized_value)),
        },
    )
