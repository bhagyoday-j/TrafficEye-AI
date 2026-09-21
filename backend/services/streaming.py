"""Live (per-frame) detection session for a camera stream.

The stored-evidence pipeline in :mod:`services.pipeline` answers the question
"was there a violation in this file?" - it runs plate detection, OCR, evidence
rendering and verification, which takes far longer than a video frame lasts. A
live overlay cannot wait for that, so this module runs only the stages that fit
in a frame budget:

    frame -> vehicle detector -> tracker -> helmet verdict -> rule engine

Everything after that (plate, OCR, evidence, verification, storage) is deferred
to :meth:`StreamSession.capture` - either triggered by a user for one specific
vehicle, or automatically once a violation has been confirmed for
``live_confirm_frames`` frames in a row. That keeps the live view responsive and
stops a single noisy frame from issuing a challan.

Two properties matter for correctness:

* **Isolation.** Several browser streams may share one process, and ByteTrack
  keeps its state on the shared model predictor, so each session gets its own
  IoU tracker instead (see ``VehicleTracker.use_model_tracker``).
* **Budget.** Helmet detection is the expensive per-vehicle stage, so its verdict
  is cached per track and refreshed every ``helmet_refresh_frames``. Non-two-
  wheelers skip it outright - the helmet rule cannot fire for a car, and the
  rider count it would compute is unused, so the model pass would be pure cost.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any

import cv2
import numpy as np

from config import Settings
from services.contracts import HelmetResult, TrackedVehicle
from services.pipeline import TrafficViolationPipeline, get_pipeline
from services.vehicle_tracker import VehicleTracker
from services.violation_rules import TWO_WHEELERS

logger = logging.getLogger(__name__)

#: Roles allowed to open a live stream. Inference is the platform's scarcest
#: resource, so an unknown or read-only role is refused rather than throttled.
LIVE_ROLES = ("super_admin", "traffic_officer", "analyst")

#: Reject oversized uploads before decoding: a 4K JPEG is ~1-2 MB and anything
#: past this is either a mistake or an attempt to exhaust memory.
MAX_FRAME_BYTES = 4 * 1024 * 1024

#: A track that has not been seen for this many frames is forgotten. Mirrors the
#: IoU tracker's own patience, so a briefly occluded vehicle keeps its id.
TRACK_TTL_FRAMES = 60


def decode_frame(data: bytes) -> np.ndarray | None:
    """Decode one JPEG/PNG frame, or ``None`` when the bytes are not an image.

    ``cv2.imdecode`` returns ``None`` rather than raising for malformed input, and
    a partially received frame is normal on a busy socket, so the caller treats
    ``None`` as "skip this frame" instead of an error.
    """
    if not data:
        return None
    if len(data) > MAX_FRAME_BYTES:
        logger.warning("dropping an oversized stream frame (%d bytes)", len(data))
        return None
    buffer = np.frombuffer(data, dtype=np.uint8)
    try:
        frame = cv2.imdecode(buffer, cv2.IMREAD_COLOR)
    except cv2.error as exc:  # pragma: no cover - depends on the OpenCV build
        logger.warning("frame decode failed: %s", exc)
        return None
    if frame is None or frame.size == 0:
        return None
    return frame


@dataclass
class LiveDetection:
    """One tracked vehicle on one frame, as the overlay needs it."""

    track_id: int
    vehicle_type: str
    confidence: float
    bbox: list[int]
    violation: str | None = None
    helmet: bool | None = None
    helmet_confidence: float = 0.0
    helmet_method: str = "n/a"
    riders: int = 1

    def to_dict(self) -> dict[str, Any]:
        return {
            "track_id": self.track_id,
            "vehicle_type": self.vehicle_type,
            "confidence": round(float(self.confidence), 4),
            "bbox": self.bbox,
            "violation": self.violation,
            "helmet": self.helmet,
            "helmet_confidence": round(float(self.helmet_confidence), 4),
            "helmet_method": self.helmet_method,
            "riders": self.riders,
        }


@dataclass
class StreamStats:
    """Counters a client can use to explain a quiet stream."""

    frames: int = 0
    vehicles_seen: int = 0
    violations_seen: int = 0
    cases_captured: int = 0
    helmet_inferences: int = 0
    last_frame_ms: float = 0.0
    #: Inference resolution chosen for this stream; a client shows it because a
    #: low value is the usual explanation for missed small/distant vehicles.
    imgsz: int | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "frames": self.frames,
            "vehicles_seen": self.vehicles_seen,
            "violations_seen": self.violations_seen,
            "cases_captured": self.cases_captured,
            "helmet_inferences": self.helmet_inferences,
            "last_frame_ms": round(self.last_frame_ms, 1),
            "imgsz": self.imgsz,
        }


class StreamSession:
    """Per-connection live detection state.

    Holds the tracker, the helmet verdict cache and the last decoded frame (which
    :meth:`capture` needs, because the evidence must come from the frame the user
    could actually see when they pressed the button).
    """

    def __init__(
        self,
        pipeline: TrafficViolationPipeline | None = None,
        tracker: VehicleTracker | None = None,
        cfg: Settings | None = None,
        helmet_refresh_frames: int = 8,
        auto_capture: bool | None = None,
        confirm_frames: int | None = None,
    ) -> None:
        self.pipeline = pipeline or get_pipeline()
        self.cfg = cfg or self.pipeline.cfg
        # A session-local tracker: ByteTrack's state lives on the shared model.
        self.tracker = tracker or VehicleTracker(
            detector=self.pipeline.detector,
            cfg=self.cfg,
            use_model_tracker=False,
        )
        self.helmet_refresh_frames = max(1, int(helmet_refresh_frames))
        self.auto_capture = bool(getattr(self.cfg, "live_auto_capture", True)) if auto_capture is None else bool(auto_capture)
        configured = confirm_frames if confirm_frames is not None else getattr(self.cfg, "live_confirm_frames", 3)
        self.confirm_frames = max(1, int(configured))
        self.stats = StreamStats()
        self.frame_index = 0
        self.last_frame: np.ndarray | None = None
        self._helmet: dict[int, tuple[HelmetResult, int]] = {}
        self._seen: dict[int, tuple[TrackedVehicle, int]] = {}
        #: Consecutive violating frames per track: ``{track_id: (violation, count)}``.
        self._streak: dict[int, tuple[str, int]] = {}
        #: Tracks already queued for, or given, a challan this session. One case
        #: per vehicle, whether it was stored automatically or on request.
        self._captured: set[int] = set()
        #: Confirmed tracks waiting for the caller to build their case, off the
        #: frame path (a case takes far longer than a frame).
        self._pending: list[tuple[int, str]] = []

    # -- lifecycle ---------------------------------------------------------
    def reset(self) -> None:
        """Forget every track (a new camera, or the user restarted the stream)."""
        self.tracker.reset()
        self._helmet.clear()
        self._seen.clear()
        self._streak.clear()
        self._captured.clear()
        self._pending.clear()
        self.frame_index = 0
        self.last_frame = None
        self.stats = StreamStats()

    # -- per-frame ---------------------------------------------------------
    def process(self, frame: np.ndarray, timestamp: datetime | str | None = None) -> list[LiveDetection]:
        """Run the fast stages for one frame and return an overlay payload."""
        if frame is None or getattr(frame, "size", 0) == 0:
            return []

        started = cv2.getTickCount()
        self.frame_index += 1
        self.last_frame = frame
        if self.stats.imgsz is None:
            # Surfaced so a client can explain "small vehicles are being missed".
            self.stats.imgsz = self.pipeline.detector.resolve_imgsz(frame)

        tracked = self.tracker.update(frame)
        detections: list[LiveDetection] = []
        violations = 0

        for vehicle in tracked:
            self._seen[vehicle.track_id] = (vehicle, self.frame_index)
            helmet = self._helmet_for(frame, vehicle)
            events = self.pipeline.rules.evaluate(vehicle, helmet)
            violation = events[0].violation if events else None
            if violation:
                violations += 1
                self._note_violation(int(vehicle.track_id), violation)
            else:
                self._streak.pop(int(vehicle.track_id), None)
            detections.append(
                LiveDetection(
                    track_id=int(vehicle.track_id),
                    vehicle_type=vehicle.cls,
                    confidence=float(vehicle.confidence),
                    bbox=[int(v) for v in vehicle.bbox],
                    violation=violation,
                    # ``None`` for vehicles the helmet rule does not apply to, so
                    # the overlay never claims "no helmet" for a car.
                    helmet=helmet.wearing if vehicle.cls in TWO_WHEELERS else None,
                    helmet_confidence=float(helmet.confidence),
                    helmet_method=helmet.method,
                    riders=int(helmet.rider_count),
                )
            )

        self._prune()
        self.stats.frames += 1
        self.stats.vehicles_seen += len(tracked)
        self.stats.violations_seen += violations
        self.stats.last_frame_ms = (cv2.getTickCount() - started) / cv2.getTickFrequency() * 1000.0
        return detections

    # -- on-demand challan -------------------------------------------------
    def capture(
        self,
        track_id: int,
        gps: str | None = None,
        timestamp: datetime | str | None = None,
    ) -> dict[str, Any] | None:
        """Build and store a full case for one tracked vehicle.

        Returns ``None`` when the track is unknown or the vehicle is not actually
        in violation - which is the honest answer if a user clicks a compliant
        rider. The verdict is recomputed here rather than reused from the cache,
        because the cached helmet verdict is up to ``helmet_refresh_frames`` old
        and a challan must not rest on a stale one.
        """
        if self.last_frame is None:
            return None
        entry = self._seen.get(int(track_id))
        if entry is None:
            return None
        vehicle = entry[0]

        helmet, violations = self.pipeline.evaluate_vehicle(self.last_frame, vehicle)
        # A capture is the freshest look we get at this vehicle, so the overlay
        # adopts the verdict whether or not a challan follows - otherwise a user
        # who clicks a compliant rider keeps seeing the stale "no helmet" badge.
        self._helmet[vehicle.track_id] = (helmet, self.frame_index)
        if not violations:
            return None

        record = self.pipeline.build_case(
            self.last_frame,
            vehicle,
            helmet,
            violations[0],
            gps=gps,
            timestamp=timestamp,
        )
        self.stats.cases_captured += 1
        # One challan per vehicle per session, whether it was asked for or
        # automatic: a track that already has a case is never captured again.
        self._captured.add(int(track_id))
        self._streak.pop(int(track_id), None)
        return record

    def take_pending_captures(self) -> list[tuple[int, str]]:
        """``(track_id, violation)`` pairs confirmed this frame, then forget them.

        Returned rather than captured in place: building a case runs plate
        detection, OCR and the evidence renderer, which is orders of magnitude
        longer than a frame, so the socket loop does it after the overlay payload
        has already gone out.
        """
        pending, self._pending = self._pending, []
        return pending

    # -- internals ---------------------------------------------------------
    def _note_violation(self, track_id: int, violation: str) -> None:
        """Count consecutive violating frames and queue a confirmed track.

        The helmet verdict is refreshed only every ``helmet_refresh_frames``, and
        a crowded or blurred frame can flip it, so a challan is only built once
        the same violation has held for ``confirm_frames`` frames.
        """
        if not self.auto_capture or track_id in self._captured:
            return
        previous, count = self._streak.get(track_id, (violation, 0))
        count = count + 1 if previous == violation else 1
        self._streak[track_id] = (violation, count)
        if count >= self.confirm_frames:
            # Marked here rather than when the case is stored: the queue is drained
            # by the socket loop, and a track that was attempted must not be
            # attempted again on the next frame.
            self._captured.add(track_id)
            self._pending.append((track_id, violation))

    def _helmet_for(self, frame: np.ndarray, vehicle: TrackedVehicle) -> HelmetResult:
        """The helmet verdict for a track, refreshed at most every N frames.

        The checkpoint runs over three views of the vehicle, so it dominates the
        frame budget; caching it is what keeps the stream interactive. A cached
        verdict always belongs to the same ``track_id``, so it cannot be borrowed
        from a different vehicle.
        """
        if vehicle.cls not in TWO_WHEELERS:
            # Not applicable, and the rider count would be discarded anyway -
            # skip the model pass and the person-count pass that precedes it.
            return HelmetResult(wearing=True, confidence=1.0, method="n/a", rider_count=1)

        cached = self._helmet.get(vehicle.track_id)
        if cached is not None and self.frame_index - cached[1] < self.helmet_refresh_frames:
            return cached[0]

        result = self.pipeline.helmet_detector.detect(frame, vehicle.bbox, vehicle.cls)
        self._helmet[vehicle.track_id] = (result, self.frame_index)
        self.stats.helmet_inferences += 1
        return result

    def _prune(self) -> None:
        """Drop state for tracks that have left the scene."""
        cutoff = self.frame_index - TRACK_TTL_FRAMES
        stale_tracks = [track_id for track_id, (_, seen) in self._seen.items() if seen < cutoff]
        for track_id in stale_tracks:
            self._seen.pop(track_id, None)
            self._helmet.pop(track_id, None)
            # A vehicle that left and came back is judged fresh; ``_captured`` is
            # deliberately kept, so it cannot be charged twice in one session.
            self._streak.pop(track_id, None)
