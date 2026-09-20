"""Stage 2 - Vehicle tracking with ByteTrack.

Input contract
    ``{"bbox": [120, 80, 250, 300], "class": "motorcycle"}`` from every frame

Output contract
    ``{"track_id": 17, "class": "motorcycle", "bbox": [120, 80, 250, 300]}``

ByteTrack ships with ultralytics (``tracker="bytetrack.yaml"``), so tracking is
performed on the same model instance that produced the detections.  A small
greedy IoU tracker is used as a fallback for the rare frames where the tracker
does not assign an id (e.g. first frame after a stream reset).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from config import Settings, settings as default_settings
from services.contracts import BBox, TrackedVehicle
from services.vehicle_detector import VehicleDetector


def iou(a: BBox, b: BBox) -> float:
    """Intersection-over-union of two ``(x1, y1, x2, y2)`` boxes."""
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    inter_x1, inter_y1 = max(ax1, bx1), max(ay1, by1)
    inter_x2, inter_y2 = min(ax2, bx2), min(ay2, by2)
    inter_w, inter_h = max(0, inter_x2 - inter_x1), max(0, inter_y2 - inter_y1)
    inter = inter_w * inter_h
    if inter == 0:
        return 0.0
    area_a = max(0, ax2 - ax1) * max(0, ay2 - ay1)
    area_b = max(0, bx2 - bx1) * max(0, by2 - by1)
    union = area_a + area_b - inter
    return inter / union if union > 0 else 0.0


class _IouTracker:
    """Minimal fallback tracker: nearest-previous match above an IoU threshold."""

    def __init__(self, threshold: float = 0.3, max_missing: int = 30, id_offset: int = 0) -> None:
        self.threshold = threshold
        self.max_missing = max_missing
        self._next_id = id_offset + 1
        self._tracks: dict[int, tuple[BBox, int]] = {}

    def update(self, boxes: list[BBox]) -> list[int]:
        ids: list[int] = []
        used: set[int] = set()
        for box in boxes:
            best_id, best_score = None, self.threshold
            for track_id, (prev_box, _) in self._tracks.items():
                if track_id in used:
                    continue
                score = iou(box, prev_box)
                if score >= best_score:
                    best_id, best_score = track_id, score
            if best_id is None:
                best_id = self._next_id
                self._next_id += 1
            used.add(best_id)
            self._tracks[best_id] = (box, 0)
            ids.append(best_id)

        for track_id in list(self._tracks):
            if track_id in used:
                continue
            box, missing = self._tracks[track_id]
            missing += 1
            if missing > self.max_missing:
                del self._tracks[track_id]
            else:
                self._tracks[track_id] = (box, missing)
        return ids


class VehicleTracker:
    """ByteTrack wrapper producing stable ids per vehicle."""

    def __init__(
        self,
        detector: VehicleDetector | None = None,
        tracker_config: str | None = None,
        cfg: Settings | None = None,
        use_model_tracker: bool = True,
    ) -> None:
        self.cfg = cfg or default_settings
        self.detector = detector or VehicleDetector(cfg=self.cfg)
        self.tracker_config = tracker_config or self.cfg.tracker_config
        # ByteTrack keeps its per-video state on the *shared* model predictor
        # (``persist=True``), so two concurrent streams using it would overwrite
        # each other's track ids. A live session therefore opts out and uses the
        # purely in-process IoU tracker, which is isolated per instance.
        self.use_model_tracker = use_model_tracker
        # Offset fallback ids so they never collide with ByteTrack ids.
        self._fallback = _IouTracker(id_offset=900_000)

    @property
    def model(self):
        return self.detector.model

    def reset(self) -> None:
        """Forget all track state (start a new video/stream)."""
        self._fallback = _IouTracker(id_offset=900_000)
        if not self.use_model_tracker:
            return
        predictor = getattr(self.model, "predictor", None)
        trackers = getattr(predictor, "trackers", None)
        if trackers:
            for tracker in trackers:
                reset = getattr(tracker, "reset", None)
                if callable(reset):
                    reset()

    def update(self, frame: np.ndarray) -> list[TrackedVehicle]:
        """Run detection + tracking on a frame and return tracked vehicles."""
        if frame is None or getattr(frame, "size", 0) == 0:
            return []

        class_ids = self.detector.class_ids
        if not class_ids:
            return []

        if not self.use_model_tracker:
            return self._update_without_model_tracker(frame)

        results = self.model.track(
            source=frame,
            persist=True,
            tracker=self.tracker_config,
            conf=self.detector.conf,
            iou=self.detector.iou,
            imgsz=self.detector.resolve_imgsz(frame),
            classes=class_ids,
            device=self.detector.device,
            verbose=False,
        )

        rows: list[tuple[BBox, str, float, int | None]] = []
        names = self.model.names
        for result in results:
            boxes = getattr(result, "boxes", None)
            if boxes is None:
                continue
            ids = boxes.id.tolist() if getattr(boxes, "id", None) is not None else [None] * len(boxes)
            for i, box in enumerate(boxes):
                xyxy = box.xyxy[0].tolist()
                rows.append(
                    (
                        (int(xyxy[0]), int(xyxy[1]), int(xyxy[2]), int(xyxy[3])),
                        names[int(box.cls[0])],
                        float(box.conf[0]),
                        None if ids[i] is None else int(ids[i]),
                    )
                )

        rows.sort(key=lambda row: row[2], reverse=True)

        missing = [i for i, row in enumerate(rows) if row[3] is None]
        if missing:
            fallback_ids = self._fallback.update([rows[i][0] for i in missing])
            for i, track_id in zip(missing, fallback_ids):
                bbox, cls, conf, _ = rows[i]
                rows[i] = (bbox, cls, conf, track_id)

        return [
            TrackedVehicle(track_id=int(track_id), cls=cls, confidence=conf, bbox=bbox)
            for bbox, cls, conf, track_id in rows
            if track_id is not None
        ]

    def _update_without_model_tracker(self, frame: np.ndarray) -> list[TrackedVehicle]:
        """Stateless detection + IoU association, isolated to this instance.

        Used by the live stream, where several sessions share one loaded model and
        ByteTrack's ``persist=True`` state would otherwise leak between them.
        """
        detections = self.detector.detect(frame)
        if not detections:
            self._fallback.update([])
            return []

        ids = self._fallback.update([detection.bbox for detection in detections])
        return [
            TrackedVehicle(track_id=track_id, cls=detection.cls, confidence=detection.confidence, bbox=detection.bbox)
            for detection, track_id in zip(detections, ids)
        ]
