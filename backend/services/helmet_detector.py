"""Stage 3 - Helmet detection.

Input contract
    the *cropped* motorcycle image (never the whole frame)::

        bike_crop = frame[y1:y2, x1:x2]

Output contract
    ``{"helmet": false, "confidence": 0.96}``

Two back-ends are supported:

* ``model`` - a fine-tuned helmet YOLO checkpoint placed at ``models/helmet.pt``
  (detects ``helmet`` / ``no_helmet`` / ``head`` classes).
* ``heuristic`` - a colour/shape fallback used when no checkpoint is present so
  the pipeline still runs end-to-end on a fresh clone.  It inspects the rider
  head region for skin-coloured pixels; a large skin ratio implies no helmet.

The checkpoint is trained on helmet/head objects viewed at close range. Handing
it the bare vehicle crop - the contract's literal input - finds **nothing** on an
ordinary traffic photo, because letterboxing a whole motorcycle shrinks the
rider's head to a few pixels. That silently pushed every real image onto the
colour heuristic, which happily cleared helmetless riders. The model is
therefore run over a few views of the vehicle (crop, padded region, whole frame)
and each detection is mapped back to frame coordinates and attributed to the
vehicle before it is used, so a wide view cannot borrow another rider's verdict.
"""
from __future__ import annotations

import logging
from pathlib import Path

import cv2
import numpy as np

from config import Settings, settings as default_settings
from services.contracts import BBox, HelmetResult
from services.vehicle_detector import VehicleDetector, crop_region

logger = logging.getLogger(__name__)

WEARING_LABELS = {"helmet", "with_helmet", "helmet_on", "rider_helmet"}
NOT_WEARING_LABELS = {"no_helmet", "without_helmet", "nohelmet", "head", "bare_head"}


class HelmetDetector:
    """Detect whether the rider on a two-wheeler is wearing a helmet."""

    def __init__(
        self,
        weights: str | Path | None = None,
        conf: float | None = None,
        cfg: Settings | None = None,
        person_counter: VehicleDetector | None = None,
    ) -> None:
        self.cfg = cfg or default_settings
        self.weights = Path(weights) if weights else self.cfg.helmet_weights
        self.conf = self.cfg.helmet_conf if conf is None else conf
        self._person_counter = person_counter
        self._model = None

    # -- model lifecycle ---------------------------------------------------
    @property
    def has_model(self) -> bool:
        return self.weights is not None and Path(self.weights).exists()

    @property
    def model(self):
        if self._model is None:
            if not self.has_model:
                raise FileNotFoundError("Helmet weights are not configured.")
            from ultralytics import YOLO

            self._model = YOLO(str(self.weights))
        return self._model

    # -- public API --------------------------------------------------------
    def detect(self, frame: np.ndarray, vehicle_bbox: BBox, vehicle_cls: str = "motorcycle") -> HelmetResult:
        """Return the helmet verdict for one tracked vehicle.

        Non-two-wheeler vehicles are always reported as ``wearing=True`` because
        the helmet rule does not apply to them.
        """
        crop, _ = crop_region(frame, vehicle_bbox)
        riders = self._count_riders(frame, vehicle_bbox, crop)

        if crop is None or crop.size == 0:
            return HelmetResult(wearing=True, confidence=0.0, method="none", rider_count=riders)

        if vehicle_cls not in ("motorcycle", "bicycle"):
            return HelmetResult(wearing=True, confidence=1.0, method="n/a", rider_count=riders)

        if self.has_model:
            result = self._detect_with_model(frame, crop, vehicle_bbox)
            if result is not None:
                result.rider_count = riders
                return result

        result = self._detect_with_heuristic(crop)
        result.rider_count = riders
        return result

    # -- back-ends ---------------------------------------------------------
    def _detect_with_model(
        self,
        frame: np.ndarray,
        crop: np.ndarray,
        vehicle_bbox: BBox,
    ) -> HelmetResult | None:
        """Consult the checkpoint over several views of the vehicle.

        Returns ``None`` when no view produced a helmet/head detection that
        belongs to this vehicle, which lets the caller fall back to the
        heuristic.
        """
        attributable = _expand_box(vehicle_bbox, self.cfg.helmet_pad)
        wearing = 0.0
        bare = 0.0
        seen = False

        for view, offset in self._model_views(frame, crop, vehicle_bbox):
            if view is None or getattr(view, "size", 0) == 0:
                continue
            try:
                predictions = self._infer(view)
            except Exception as exc:  # defensive: a broken checkpoint must not fail the request
                logger.warning("Helmet model inference failed on a %s view (%s)", view.shape[:2], exc)
                continue

            for label, conf, box in predictions:
                if label not in WEARING_LABELS and label not in NOT_WEARING_LABELS:
                    continue
                # Map the detection back to frame coordinates before deciding
                # whose head it is: a whole-frame view also sees other riders.
                frame_box = (box[0] + offset[0], box[1] + offset[1], box[2] + offset[0], box[3] + offset[1])
                if not _centre_inside(attributable, frame_box):
                    continue
                seen = True
                if label in WEARING_LABELS:
                    wearing = max(wearing, conf)
                else:
                    bare = max(bare, conf)

        if not seen:
            return None
        return HelmetResult(wearing=wearing >= bare, confidence=max(wearing, bare), method="model")

    def _model_views(
        self,
        frame: np.ndarray,
        crop: np.ndarray,
        vehicle_bbox: BBox,
    ) -> list[tuple[np.ndarray, tuple[int, int]]]:
        """Views to run the checkpoint over, with their frame offsets.

        The bare crop is kept because it is the documented contract input, but
        the padded region is what actually works: it holds the rider at the
        scale the checkpoint was trained on without dragging in the whole scene.
        The full frame is the last resort for vehicles that are tiny in a wide
        shot, and is skipped when ``HELMET_FRAME_SCAN`` is off.
        """
        views: list[tuple[np.ndarray, tuple[int, int]]] = [(crop, (0, 0))]

        padded, offset = crop_region(frame, _expand_box(vehicle_bbox, self.cfg.helmet_pad))
        if padded is not None:
            views.append((padded, offset))
        if self.cfg.helmet_frame_scan:
            views.append((frame, (0, 0)))
        return views

    def _infer(self, view: np.ndarray) -> list[tuple[str, float, tuple[int, int, int, int]]]:
        """Run the checkpoint on one view: ``(normalised label, conf, xyxy)``.

        When no size is configured ``imgsz`` is omitted so ultralytics uses the
        resolution the checkpoint was trained at (fine-tuned helmet models are
        often trained much smaller than 640).
        """
        kwargs: dict = {"source": view, "conf": self.conf, "device": self.cfg.device, "verbose": False}
        if self.cfg.helmet_imgsz:
            kwargs["imgsz"] = self.cfg.helmet_imgsz
        results = self.model.predict(**kwargs)

        names = self.model.names
        found: list[tuple[str, float, tuple[int, int, int, int]]] = []
        for result in results:
            boxes = getattr(result, "boxes", None)
            if boxes is None:
                continue
            for box in boxes:
                label = str(names[int(box.cls[0])]).lower().replace("-", "_").replace(" ", "_")
                xyxy = tuple(int(v) for v in box.xyxy[0].tolist())
                found.append((label, float(box.conf[0]), xyxy))
        return found

    def _detect_with_heuristic(self, crop: np.ndarray) -> HelmetResult:
        """Skin-tone ratio in the rider head region (upper ~40% of the crop)."""
        height = crop.shape[0]
        head_region = crop[: max(1, int(height * 0.40)), :]
        if head_region.size == 0:
            return HelmetResult(wearing=True, confidence=0.0, method="heuristic")

        hsv = cv2.cvtColor(head_region, cv2.COLOR_BGR2HSV)
        lower = cv2.inRange(hsv, np.array([0, 40, 60], dtype=np.uint8), np.array([25, 180, 255], dtype=np.uint8))
        upper = cv2.inRange(hsv, np.array([160, 40, 60], dtype=np.uint8), np.array([180, 180, 255], dtype=np.uint8))
        skin = cv2.countNonZero(cv2.bitwise_or(lower, upper))
        ratio = skin / float(head_region.shape[0] * head_region.shape[1])

        # >18% skin in the head area is treated as an exposed head (no helmet).
        threshold = 0.18
        if ratio >= threshold:
            confidence = float(min(0.95, 0.55 + (ratio - threshold)))
            return HelmetResult(wearing=False, confidence=confidence, method="heuristic")
        confidence = float(min(0.95, 0.55 + (threshold - ratio) * 2))
        return HelmetResult(wearing=True, confidence=confidence, method="heuristic")

    # -- helpers -----------------------------------------------------------
    def _count_riders(self, frame: np.ndarray, vehicle_bbox: BBox, crop: np.ndarray | None) -> int:
        """Best-effort rider count (used by the triple-riding rule)."""
        if self._person_counter is None or crop is None:
            return 1
        try:
            return max(1, self._person_counter.count_people(frame, region=vehicle_bbox))
        except Exception:  # pragma: no cover - optional feature
            return 1


def _expand_box(bbox: BBox, factor: float) -> BBox:
    """Grow a box by ``factor`` of its own width/height on every side."""
    x1, y1, x2, y2 = (int(v) for v in bbox)
    pad_x = int((x2 - x1) * factor)
    pad_y = int((y2 - y1) * factor)
    return (x1 - pad_x, y1 - pad_y, x2 + pad_x, y2 + pad_y)


def _centre_inside(outer: BBox, inner: BBox) -> bool:
    """True when ``inner``'s centre falls inside ``outer``.

    Used to decide whether a helmet detection belongs to the tracked vehicle, so
    a whole-frame view that also sees other riders cannot hijack the verdict.
    """
    centre_x = (inner[0] + inner[2]) / 2.0
    centre_y = (inner[1] + inner[3]) / 2.0
    return outer[0] <= centre_x <= outer[2] and outer[1] <= centre_y <= outer[3]
