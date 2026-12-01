"""Tests for image security validation, resizing, and VisionAgent offline behavior."""

from __future__ import annotations

import io

from PIL import Image

from agents.vision_agent import VisionAgent
from config import MAX_IMAGE_DIMENSION
from utils.image_processing import load_and_resize_image
from utils.validators import validate_image_upload


def _make_png_bytes(width: int = 320, height: int = 240) -> bytes:
    img = Image.new("RGB", (width, height), color=(20, 40, 80))
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def test_validate_image_rejects_bad_extension_and_fake_bytes() -> None:
    png_bytes = _make_png_bytes()
    bad_ext = validate_image_upload(png_bytes, "payload.exe", "image/png")
    assert not bad_ext.is_valid

    bad_mime = validate_image_upload(png_bytes, "scene.png", "application/x-msdownload")
    assert not bad_mime.is_valid

    corrupt = validate_image_upload(b"not-a-real-image", "fake.jpg", "image/jpeg")
    assert not corrupt.is_valid


def test_validate_image_accepts_valid_png_and_enforces_size() -> None:
    png_bytes = _make_png_bytes()
    ok = validate_image_upload(png_bytes, "../dir/scene.png", "image/png")
    assert ok.is_valid
    assert ok.sanitized_value["filename"] == "scene.png"

    too_big = validate_image_upload(png_bytes, "scene.png", "image/png", max_bytes=10)
    assert not too_big.is_valid


def test_resize_preserves_aspect_ratio() -> None:
    oversized = _make_png_bytes(width=2560, height=1280)
    img, orig_sz, new_sz = load_and_resize_image(oversized, max_dimension=MAX_IMAGE_DIMENSION)
    assert orig_sz == (2560, 1280)
    assert new_sz == (1280, 640)
    assert img.size == (1280, 640)


def test_vision_agent_graceful_fallback_when_model_unavailable() -> None:
    agent = VisionAgent(model_loader=lambda _: (None, "Simulated offline failure"))
    res = agent.analyze_image_bytes(_make_png_bytes())
    assert res.success is True
    assert res.model_available is False
    assert res.people_count == 0
    assert "does NOT detect" in res.disclaimer


def test_vision_agent_with_mock_detector_counts_people_and_vehicles() -> None:
    class MockYOLO:
        def predict(self, source, conf=0.25, verbose=False):
            return [
                {"label": "person", "confidence": 0.91, "bbox": [10, 10, 60, 120]},
                {"label": "person", "confidence": 0.84, "bbox": [70, 20, 110, 130]},
                {"label": "car", "confidence": 0.78, "bbox": [130, 50, 220, 110]},
                {"label": "truck", "confidence": 0.80, "bbox": [230, 40, 310, 120]},
            ]

    agent = VisionAgent(model=MockYOLO())
    res = agent.analyze_image_bytes(_make_png_bytes())
    assert res.success is True
    assert res.model_available is True
    assert res.people_count == 2
    assert res.vehicle_count == 2
    assert res.annotated_image is not None
