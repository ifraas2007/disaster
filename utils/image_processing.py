"""Safe image loading, aspect-ratio resizing, and detection annotation helpers."""

from __future__ import annotations

import io
from typing import Any, Dict, List, Tuple

import cv2
import numpy as np
from PIL import Image, ImageOps

from config import MAX_IMAGE_DIMENSION


def load_and_resize_image(
    image_bytes: bytes,
    max_dimension: int = MAX_IMAGE_DIMENSION,
) -> Tuple[Image.Image, Tuple[int, int], Tuple[int, int]]:
    """Decode validated bytes to RGB PIL Image and resize preserving aspect ratio.

    Returns:
        (processed_pil_image, original_size, resized_size)
    """
    with Image.open(io.BytesIO(image_bytes)) as raw_img:
        img = ImageOps.exif_transpose(raw_img).convert("RGB")

    original_size = img.size  # (width, height)
    width, height = original_size
    longest = max(width, height)

    if longest > max_dimension:
        scale = max_dimension / float(longest)
        new_size = (max(1, int(round(width * scale))), max(1, int(round(height * scale))))
        img = img.resize(new_size, Image.Resampling.LANCZOS)

    return img, original_size, img.size


def annotate_detections(
    pil_image: Image.Image,
    detections: List[Dict[str, Any]],
) -> Image.Image:
    """Draw accessible, high-contrast bounding boxes and confidence labels on an image.

    Does not mutate the input PIL Image.
    """
    rgb_array = np.array(pil_image.convert("RGB"))
    bgr_array = cv2.cvtColor(rgb_array, cv2.COLOR_RGB2BGR)

    for det in detections:
        bbox = det.get("bbox")
        if not bbox or len(bbox) != 4:
            continue
        x1, y1, x2, y2 = [int(round(v)) for v in bbox]
        label = str(det.get("label", "object"))
        conf = float(det.get("confidence", 0.0))

        # High-contrast BGR colors: Cyan-Gold for person, Cyan for vehicles
        if label == "person":
            box_color = (92, 59, 255)  # Emergency red-coral in BGR (#FF3B5C)
        else:
            box_color = (255, 229, 0)  # Bright cyan in BGR (#00E5FF)

        cv2.rectangle(bgr_array, (x1, y1), (x2, y2), box_color, 2)

        tag = f"{label.upper()} {conf:.0%}"
        (tw, th), baseline = cv2.getTextSize(tag, cv2.FONT_HERSHEY_SIMPLEX, 0.52, 1)
        label_top = max(0, y1 - th - baseline - 6)
        cv2.rectangle(
            bgr_array,
            (x1, label_top),
            (x1 + tw + 8, label_top + th + baseline + 6),
            box_color,
            -1,
        )
        text_color = (255, 255, 255) if label == "person" else (10, 20, 35)
        cv2.putText(
            bgr_array,
            tag,
            (x1 + 4, label_top + th + 2),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.52,
            text_color,
            1,
            cv2.LINE_AA,
        )

    annotated_rgb = cv2.cvtColor(bgr_array, cv2.COLOR_BGR2RGB)
    return Image.fromarray(annotated_rgb)
