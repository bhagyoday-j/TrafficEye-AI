"""Stage 5 - Number plate detection.

Input contract
    the vehicle crop (bike #17 image), shape ``(640, 640, 3)``

Output contract
    ``{"plate_bbox": [200, 150, 320, 200], "confidence": 0.94}``

A fine-tuned checkpoint at ``models/plate.pt`` is used when present.  Otherwise
the detector falls back to classical CV: an edge -> contour search that keeps
wide, rectangular, high-solidity regions, which is where number plates live.
"""
from __future__ import annotations

import logging
from pathlib import Path

import cv2
import numpy as np

from config import Settings, settings as default_settings
from services.contracts import PlateDetection

logger = logging.getLogger(__name__)


class PlateDetector:
    """Locate the number plate inside a vehicle crop."""

    def __init__(
        self,
        weights: str | Path | None = None,
        conf: float | None = None,
        cfg: Settings | None = None,
    ) -> None:
        self.cfg = cfg or default_settings
        self.weights = Path(weights) if weights else self.cfg.plate_weights
        self.conf = self.cfg.plate_conf if conf is None else conf
        self._model = None

    @property
    def has_model(self) -> bool:
        return self.weights is not None and Path(self.weights).exists()

    @property
    def model(self):
        if self._model is None:
            if not self.has_model:
                raise FileNotFoundError("Plate weights are not configured.")
            from ultralytics import YOLO

            self._model = YOLO(str(self.weights))
        return self._model

    # -- public API --------------------------------------------------------
    def detect(self, vehicle_crop: np.ndarray) -> PlateDetection | None:
        """Return the most likely plate box *relative to the crop*, or ``None``."""
        if vehicle_crop is None or vehicle_crop.size == 0:
            return None

        if self.has_model:
            detection = self._detect_with_model(vehicle_crop)
            if detection is not None:
                return detection
        return self._detect_with_heuristic(vehicle_crop)

    def crop_plate(self, vehicle_crop: np.ndarray, detection: PlateDetection) -> np.ndarray | None:
        """Cut the plate image out of the vehicle crop using a detection."""
        x1, y1, x2, y2 = detection.plate_bbox
        h, w = vehicle_crop.shape[:2]
        # Add a small margin so OCR keeps the plate border characters.
        pad_x = int(max(2, (x2 - x1) * 0.05))
        pad_y = int(max(2, (y2 - y1) * 0.10))
        x1, y1 = max(0, x1 - pad_x), max(0, y1 - pad_y)
        x2, y2 = min(w, x2 + pad_x), min(h, y2 + pad_y)
        if x2 <= x1 or y2 <= y1:
            return None
        return vehicle_crop[y1:y2, x1:x2]

    # -- back-ends ---------------------------------------------------------
    def _detect_with_model(self, crop: np.ndarray) -> PlateDetection | None:
        # When no size is configured we omit ``imgsz`` so the checkpoint's own
        # training resolution is used.
        kwargs: dict = {"source": crop, "conf": self.conf, "device": self.cfg.device, "verbose": False}
        if self.cfg.plate_imgsz:
            kwargs["imgsz"] = self.cfg.plate_imgsz
        try:
            results = self.model.predict(**kwargs)
        except Exception as exc:  # defensive: fall back to the contour search
            logger.warning("Plate model inference failed (%s); using contour search", exc)
            return None

        best: PlateDetection | None = None
        for result in results:
            boxes = getattr(result, "boxes", None)
            if boxes is None:
                continue
            for box in boxes:
                conf = float(box.conf[0])
                if best is None or conf > best.confidence:
                    xyxy = box.xyxy[0].tolist()
                    best = PlateDetection(
                        plate_bbox=(int(xyxy[0]), int(xyxy[1]), int(xyxy[2]), int(xyxy[3])),
                        confidence=conf,
                        method="model",
                    )
        return best

    def _detect_with_heuristic(self, crop: np.ndarray) -> PlateDetection | None:
        gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
        gray = cv2.bilateralFilter(gray, 11, 17, 17)
        edges = cv2.Canny(gray, 30, 200)
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (17, 5))
        closed = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, kernel)

        contours, _ = cv2.findContours(closed, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
        crop_area = float(crop.shape[0] * crop.shape[1])

        best: tuple[float, BBox] | None = None
        for contour in contours:
            area = cv2.contourArea(contour)
            if area < crop_area * 0.005 or area > crop_area * 0.35:
                continue
            rect = cv2.minAreaRect(contour)
            (_, _), (rect_w, rect_h), _ = rect
            if rect_h == 0 or rect_w == 0:
                continue
            aspect = max(rect_w, rect_h) / min(rect_w, rect_h)
            if not 1.8 <= aspect <= 6.5:  # plates are wide and short
                continue
            rectangularity = area / float(rect_w * rect_h)
            if rectangularity < 0.60:
                continue

            # Prefer aspect ratios near 3:1 and larger, well-filled regions.
            aspect_score = 1.0 - min(abs(aspect - 3.2) / 3.2, 1.0)
            score = 0.5 * aspect_score + 0.5 * rectangularity
            x, y, w, h = cv2.boundingRect(contour)
            if best is None or score > best[0]:
                best = (score, (int(x), int(y), int(x + w), int(y + h)))

        if best is None:
            return None
        score, bbox = best
        confidence = float(min(0.85, 0.35 + 0.5 * score))
        if confidence < self.conf:
            return None
        return PlateDetection(plate_bbox=bbox, confidence=confidence, method="heuristic")
