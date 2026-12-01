"""Central configuration constants and styling tokens for RESQ-X."""

from __future__ import annotations

from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
OUTPUTS_DIR = BASE_DIR / "outputs"
SAMPLE_SCENARIOS_PATH = DATA_DIR / "sample_scenarios.json"

APP_TITLE = "RESQ-X"
APP_SUBTITLE = "NavIC-Enabled Multi-Disaster Intelligence & Autonomous Rescue Simulator"
APP_VERSION = "1.0.0"

SUPPORTED_DISASTERS = ("Flood", "Earthquake", "Cyclone")

SEVERITY_LEVELS = {
    1: "Low",
    2: "Moderate",
    3: "High",
    4: "Severe",
    5: "Critical",
}

URGENCY_LEVELS = ("Low", "Moderate", "High", "Immediate")

ROAD_ACCESSIBILITY_STATES = (
    "Clear",
    "Partially Blocked",
    "Severely Restricted",
    "Blocked / Cut Off",
)

PRIORITY_CATEGORIES = ("CRITICAL", "HIGH", "MEDIUM", "LOW")

PRIORITY_THRESHOLDS = {
    "CRITICAL": 75.0,
    "HIGH": 55.0,
    "MEDIUM": 35.0,
    "LOW": 0.0,
}

# Upload security limits
ALLOWED_IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png"}
ALLOWED_IMAGE_MIMES = {"image/jpeg", "image/png"}
MAX_IMAGE_SIZE_BYTES = 10 * 1024 * 1024  # 10 MB
MAX_IMAGE_DIMENSION = 1280

# YOLO configuration
YOLO_MODEL_NAME = "yolov8n.pt"
YOLO_CONFIDENCE_THRESHOLD = 0.25
TARGET_VISION_CLASSES = {
    0: "person",
    1: "bicycle",
    2: "car",
    3: "motorcycle",
    5: "bus",
    7: "truck",
}

# Coordinate bounds (WGS84 & India regional reference window for advisory checks)
MIN_LATITUDE = -90.0
MAX_LATITUDE = 90.0
MIN_LONGITUDE = -180.0
MAX_LONGITUDE = 180.0

INDIA_ADVISORY_BOUNDS = {
    "min_lat": 6.0,
    "max_lat": 38.5,
    "min_lon": 68.0,
    "max_lon": 98.0,
}

# Positioning sources
POSITION_SOURCE_SIMULATED = "SIMULATED_NAVIC"
POSITION_SOURCE_RECEIVER = "NAVIC_RECEIVER_INPUT"
POSITION_SOURCE_MANUAL = "MANUAL_FALLBACK"

# Theme palette (Dark Navy, Cyan Highlights, Emergency Red Accents)
THEME_COLORS = {
    "bg_primary": "#06101F",
    "bg_card": "#0D1B2E",
    "bg_card_alt": "#132640",
    "border": "#1F3A5F",
    "cyan": "#00E5FF",
    "red": "#FF3B5C",
    "amber": "#FFB020",
    "green": "#10B981",
    "text_primary": "#F1F5F9",
    "text_muted": "#94A3B8",
}
