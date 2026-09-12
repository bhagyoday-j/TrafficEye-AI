"""Stage 1 - Vehicle detection with YOLO11.

Input contract
    frame image, shape ``(640, 640, 3)`` RGB pixel values

Output contract
    ``[{"class": "motorcycle", "confidence": 0.97, "bbox": [120, 80, 250, 300]}]``

The model only sees pixels; everything downstream consumes boxes, not frames.
"""
from __future__ import annotations

from pathlib import Path
from typing import Iterable

import numpy as np

from config import Settings, settings as default_settings
from services.contracts import BBox, VehicleDetection

# COCO classes that are vehicles, in the order used by the pretrained model.
VEHICLE_CLASSES: tuple[str, ...] = ("bicycle", "car", "motorcycle", "bus", "truck")
TWO_WHEELER_CLASSES: tuple[str, ...] = ("motorcycle", "bicycle")


class VehicleDetector:
    """Thin, lazily-loaded wrapper around an ultralytics YOLO11 detector."""

    def __init__(
        self,
        weights: str | Path | None = None,
        conf: float | None = None,
        iou: float | None = None,
        imgsz: int | None = None,
        device: str | None = None,
        cfg: Settings | None = None,
    ) -> None:
        self.cfg = cfg or default_settings
        self.weights = Path(weights) if weights else self.cfg.vehicle_weights
        self.conf = self.cfg.vehicle_conf if conf is None else conf
        self.iou = self.cfg.vehicle_iou if iou is None else iou
        self.imgsz = self.cfg.imgsz if imgsz is None else imgsz
        self.device = self.cfg.device if device is None else device
        self._model = None

    def resolve_imgsz(self, frame: np.ndarray) -> int:
        """Inference size for this frame.

        Vehicles are small relative to a 1080p phone frame, and ultralytics
        letterboxes the whole frame into a square ``imgsz`` - so running a
        1920x1080 frame at 640 throws away most of the detail and distant bikes
        simply vanish. When no size is pinned we scale with the frame, capped by
        ``IMGSZ_MAX`` to keep CPU inference reasonable.
        """
        if self.imgsz:
            return int(self.imgsz)
        if frame is None or getattr(frame, "shape", None) is None:
            return 640
        long_side = max(frame.shape[0], frame.shape[1])
        cap = max(320, int(self.cfg.imgsz_max))
        for size in (640, 960, 1280, 1600):
            if size >= cap:
                return cap
            if long_side <= size:
                return size
        return cap

    # -- model lifecycle ---------------------------------------------------
    @property
    def weights_available(self) -> bool:
        return self.weights.exists()

    @property
    def model(self):
        """Load the YOLO model on first use."""
        if self._model is None:
            if not self.weights.exists():
                raise FileNotFoundError(
                    f"Vehicle weights not found at '{self.weights}'. "
                    "Place yolo11n.pt in backend/models/ or set VEHICLE_WEIGHTS."
                )
            from ultralytics import YOLO  # imported lazily: heavy dependency

            self._model = YOLO(str(self.weights))
        return self._model

    @property
    def class_ids(self) -> list[int]:
        """Class indices of the vehicle classes present in the model names."""
        names: dict[int, str] = self.model.names
        return [i for i, name in names.items() if name in VEHICLE_CLASSES]

    @property
    def person_class_id(self) -> int | None:
        names: dict[int, str] = self.model.names
        for i, name in names.items():
            if name == "person":
                return i
        return None

    # -- inference ---------------------------------------------------------
    def detect(self, frame: np.ndarray) -> list[VehicleDetection]:
        """Return vehicle detections for a single frame, highest confidence first."""
        if frame is None or getattr(frame, "size", 0) == 0:
            return []

        class_ids = self.class_ids
        if not class_ids:
            return []

        results = self.model.predict(
            source=frame,
            conf=self.conf,
            iou=self.iou,
            imgsz=self.resolve_imgsz(frame),
            classes=class_ids,
            device=self.device,
            verbose=False,
        )

        detections: list[VehicleDetection] = []
        names = self.model.names
        for result in results:
            boxes = getattr(result, "boxes", None)
            if boxes is None:
                continue
            for box in boxes:
                xyxy = box.xyxy[0].tolist()
                detections.append(
                    VehicleDetection(
                        cls=names[int(box.cls[0])],
                        confidence=float(box.conf[0]),
                        bbox=(int(xyxy[0]), int(xyxy[1]), int(xyxy[2]), int(xyxy[3])),
                    )
                )

        detections.sort(key=lambda d: d.confidence, reverse=True)
        return detections

    def count_people(self, frame: np.ndarray, region: BBox | None = None) -> int:
        """Count ``person`` detections, optionally restricted to a crop region."""
        person_id = self.person_class_id
        if person_id is None:
            return 0

        crop = frame
        offset = (0, 0)
        if region is not None:
            crop, offset = _crop(frame, region)
            if crop is None:
                return 0

        results = self.model.predict(
            source=crop,
            conf=self.conf,
            imgsz=self.resolve_imgsz(crop),
            classes=[person_id],
            device=self.device,
            verbose=False,
        )
        count = 0
        for result in results:
            boxes = getattr(result, "boxes", None)
            if boxes is None:
                continue
            count += len(boxes)
        return count


def _crop(frame: np.ndarray, bbox: BBox) -> tuple[np.ndarray | None, tuple[int, int]]:
    """Clip ``bbox`` to the frame and return ``(crop, (x_offset, y_offset))``."""
    h, w = frame.shape[:2]
    x1, y1, x2, y2 = (int(v) for v in bbox)
    x1, y1 = max(0, x1), max(0, y1)
    x2, y2 = min(w, x2), min(h, y2)
    if x2 <= x1 or y2 <= y1:
        return None, (0, 0)
    return frame[y1:y2, x1:x2], (x1, y1)


crop_region = _crop  # public alias used by other stages


def filter_two_wheelers(detections: Iterable[VehicleDetection]) -> list[VehicleDetection]:
    return [d for d in detections if d.cls in TWO_WHEELER_CLASSES]
