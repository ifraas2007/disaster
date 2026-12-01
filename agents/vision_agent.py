"""Agent 1: AI Vision Agent using YOLOv8n with graceful fallback and caching support."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Tuple

from PIL import Image

from config import TARGET_VISION_CLASSES, YOLO_CONFIDENCE_THRESHOLD, YOLO_MODEL_NAME
from utils.image_processing import annotate_detections, load_and_resize_image


@dataclass
class VisionAnalysisResult:
    """Structured output returned by VisionAgent."""

    success: bool
    model_available: bool
    model_name: str
    people_count: int
    vehicle_count: int
    class_counts: Dict[str, int]
    detections: List[Dict[str, Any]]
    summary: str
    disclaimer: str
    original_size: Tuple[int, int] = (0, 0)
    processed_size: Tuple[int, int] = (0, 0)
    annotated_image: Optional[Image.Image] = None
    processed_image: Optional[Image.Image] = None
    error_message: str = ""
    extra_notes: List[str] = field(default_factory=list)


def load_yolo_model(model_name: str = YOLO_MODEL_NAME) -> Tuple[Optional[Any], str]:
    """Safely load YOLOv8n weights without raising raw exceptions to the UI."""
    try:
        from ultralytics import YOLO

        model = YOLO(model_name)
        return model, "YOLOv8n model loaded successfully."
    except Exception:
        return (
            None,
            "YOLOv8n weights could not be loaded (offline environment or download failure). "
            "Continuing safely in fallback mode; you may enter observed counts manually.",
        )


class VisionAgent:
    """Agent 1: Detects people and vehicles in disaster images using YOLOv8n."""

    DISCLAIMER = (
        "Scope Notice: General YOLOv8n object detection identifies people and vehicles "
        "(car, bus, truck, motorcycle, bicycle) in 2D frames. It does NOT detect or validate "
        "building structural damage and does NOT determine exact GPS locations of objects inside an image."
    )

    def __init__(
        self,
        model: Optional[Any] = None,
        model_loader: Optional[Callable[[str], Tuple[Optional[Any], str]]] = None,
        confidence_threshold: float = YOLO_CONFIDENCE_THRESHOLD,
    ) -> None:
        self._model = model
        self._model_loader = model_loader or load_yolo_model
        self._confidence_threshold = confidence_threshold
        self._load_attempted = model is not None
        self._load_status_message = "Model injected." if model is not None else ""

    def ensure_model(self) -> Tuple[bool, str]:
        """Lazy-load the YOLO model once and remember failures gracefully."""
        if self._model is not None:
            return True, self._load_status_message or "Model ready."
        if self._load_attempted:
            return False, self._load_status_message

        self._load_attempted = True
        model, message = self._model_loader(YOLO_MODEL_NAME)
        self._model = model
        self._load_status_message = message
        return model is not None, message

    def analyze_image_bytes(
        self,
        image_bytes: bytes,
        confidence_threshold: Optional[float] = None,
    ) -> VisionAnalysisResult:
        """Resize image safely, run YOLO inference, and return structured detections."""
        conf = confidence_threshold if confidence_threshold is not None else self._confidence_threshold
        try:
            processed_img, orig_size, proc_size = load_and_resize_image(image_bytes)
        except Exception:
            return VisionAnalysisResult(
                success=False,
                model_available=False,
                model_name=YOLO_MODEL_NAME,
                people_count=0,
                vehicle_count=0,
                class_counts={},
                detections=[],
                summary="Failed to decode image safely.",
                disclaimer=self.DISCLAIMER,
                error_message="Image could not be decoded for vision analysis.",
            )

        return self.analyze_pil_image(
            processed_img,
            original_size=orig_size,
            processed_size=proc_size,
            confidence_threshold=conf,
        )

    def analyze_pil_image(
        self,
        pil_image: Image.Image,
        original_size: Optional[Tuple[int, int]] = None,
        processed_size: Optional[Tuple[int, int]] = None,
        confidence_threshold: Optional[float] = None,
    ) -> VisionAnalysisResult:
        """Run object detection on an already-loaded RGB PIL image."""
        conf = confidence_threshold if confidence_threshold is not None else self._confidence_threshold
        orig_sz = original_size or pil_image.size
        proc_sz = processed_size or pil_image.size

        model_ready, status_msg = self.ensure_model()
        if not model_ready or self._model is None:
            return VisionAnalysisResult(
                success=True,
                model_available=False,
                model_name=YOLO_MODEL_NAME,
                people_count=0,
                vehicle_count=0,
                class_counts={},
                detections=[],
                summary=(
                    "Vision model unavailable in current environment; zero automated detections recorded. "
                    "Use manual field count override in the workflow."
                ),
                disclaimer=self.DISCLAIMER,
                original_size=orig_sz,
                processed_size=proc_sz,
                annotated_image=pil_image.copy(),
                processed_image=pil_image,
                error_message=status_msg,
            )

        try:
            raw_results = self._model.predict(source=pil_image, conf=conf, verbose=False)
            detections = self._extract_detections(raw_results)
        except Exception:
            return VisionAnalysisResult(
                success=False,
                model_available=False,
                model_name=YOLO_MODEL_NAME,
                people_count=0,
                vehicle_count=0,
                class_counts={},
                detections=[],
                summary="Inference failed safely without crashing the platform.",
                disclaimer=self.DISCLAIMER,
                original_size=orig_sz,
                processed_size=proc_sz,
                annotated_image=pil_image.copy(),
                processed_image=pil_image,
                error_message="Object detection inference encountered an error on this image.",
            )

        class_counts: Dict[str, int] = {}
        for det in detections:
            lbl = det["label"]
            class_counts[lbl] = class_counts.get(lbl, 0) + 1

        people_count = class_counts.get("person", 0)
        vehicle_count = sum(
            count for lbl, count in class_counts.items() if lbl in {"car", "bus", "truck", "motorcycle", "bicycle"}
        )

        annotated = annotate_detections(pil_image, detections)
        summary = self._build_summary(people_count, vehicle_count, class_counts)

        return VisionAnalysisResult(
            success=True,
            model_available=True,
            model_name=YOLO_MODEL_NAME,
            people_count=people_count,
            vehicle_count=vehicle_count,
            class_counts=class_counts,
            detections=detections,
            summary=summary,
            disclaimer=self.DISCLAIMER,
            original_size=orig_sz,
            processed_size=proc_sz,
            annotated_image=annotated,
            processed_image=pil_image,
        )

    @staticmethod
    def _extract_detections(raw_results: Any) -> List[Dict[str, Any]]:
        """Normalize Ultralytics or mock prediction output into structured dicts."""
        detections: List[Dict[str, Any]] = []
        if not raw_results:
            return detections

        first = raw_results[0]
        # Support simple list-of-dicts mocks directly for testing
        if isinstance(first, dict) and "label" in first:
            return [
                {
                    "label": str(item["label"]),
                    "confidence": round(float(item.get("confidence", 0.0)), 4),
                    "bbox": [float(v) for v in item.get("bbox", [0, 0, 0, 0])],
                }
                for item in raw_results
            ]

        boxes = getattr(first, "boxes", None)
        names = getattr(first, "names", {}) or {}
        if boxes is None:
            return detections

        for box in boxes:
            cls_idx = int(box.cls[0]) if hasattr(box.cls, "__len__") else int(box.cls)
            conf_val = float(box.conf[0]) if hasattr(box.conf, "__len__") else float(box.conf)
            xyxy = box.xyxy[0].tolist() if hasattr(box.xyxy[0], "tolist") else list(box.xyxy[0])

            label = TARGET_VISION_CLASSES.get(cls_idx) or str(names.get(cls_idx, "")).lower()
            if label not in TARGET_VISION_CLASSES.values():
                continue

            detections.append(
                {
                    "label": label,
                    "confidence": round(conf_val, 4),
                    "bbox": [round(float(v), 2) for v in xyxy],
                }
            )
        return detections

    @staticmethod
    def _build_summary(people: int, vehicles: int, counts: Dict[str, int]) -> str:
        """Create human-readable summary of detected objects."""
        if not counts:
            return "No target objects (people or vehicles) detected above confidence threshold."
        parts = [f"{lbl}: {cnt}" for lbl, cnt in sorted(counts.items())]
        return (
            f"Detected {people} person(s) and {vehicles} vehicle(s) "
            f"across {sum(counts.values())} bounding boxes ({', '.join(parts)})."
        )
