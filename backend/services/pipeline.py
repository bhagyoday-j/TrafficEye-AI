"""End-to-end orchestrator for the TrafficEye AI pipeline.

::

    Video -> Vehicle Detector -> Vehicle Tracker -> Violation Detector
          -> Plate Detector -> OCR -> Evidence Generator -> Verification Engine

Each stage consumes exactly the output contract of the previous one (see
``services/contracts.py``).  The pipeline is intentionally lazy: model weights
are only loaded the first time ``process_frame`` runs.
"""
from __future__ import annotations

import threading
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from config import Settings, settings as default_settings
from services.contracts import EvidenceRecord, HelmetResult, OCRResult, PlateDetection, TrackedVehicle, ViolationEvent
from services.evidence_generator import EvidenceGenerator
from services.helmet_detector import HelmetDetector
from services.ocr import PlateOCR
from services.plate_detector import PlateDetector
from services.storage import ChallanStore
from services.vehicle_detector import VehicleDetector, crop_region
from services.vehicle_tracker import VehicleTracker
from services.verification import VerificationEngine
from services.violation_rules import ViolationRuleEngine

#: Extra padding (as a fraction of the detected box) tried when the tight plate
#: crop does not produce a usable reading.
#:
#: ``models/plate.pt`` under-covers on real plates - on a clean, well-lit
#: ``MH12DE5678`` it returned a box missing the leading state characters, so OCR
#: read ``L2DE5678`` from that crop, the format check failed and an identifiable
#: vehicle was rejected.  The same plate read from a box padded by this fraction
#: comes back exact, so a failing tight read is retried wider before the plate is
#: given up on.  The tight crop is still tried first (and is usually right), so
#: the extra read only happens when it failed.
PLATE_CROP_PADS: tuple[float, ...] = (0.5,)

#: Human-readable description of the pipeline contract (used by the API and docs).
STAGES: list[dict[str, str]] = [
    {"stage": "Vehicle Detector (YOLO11)", "model": "yolo11n.pt", "input": "Video Frame", "output": "Vehicle Bounding Box"},
    {"stage": "Vehicle Tracker (ByteTrack)", "model": "bytetrack.yaml", "input": "Bounding Boxes", "output": "Vehicle ID"},
    {"stage": "Helmet Detector", "model": "helmet.pt | heuristic", "input": "Vehicle Crop", "output": "Helmet / No Helmet"},
    {"stage": "Rule Engine", "model": "rules", "input": "Vehicle + Helmet Data", "output": "Violation Type"},
    {"stage": "Plate Detector", "model": "plate.pt | contour CV", "input": "Vehicle Image", "output": "Plate Bounding Box"},
    {"stage": "EasyOCR / PaddleOCR", "model": "ocr", "input": "Plate Crop", "output": "Plate Number"},
    {"stage": "Evidence Engine", "model": "renderer", "input": "All Metadata", "output": "Violation Record"},
    {"stage": "Verification Engine", "model": "thresholds", "input": "Record + Confidence Scores", "output": "Verified Challan"},
]


@dataclass
class RunStats:
    """Counters explaining what a run actually did (surfaced by the API).

    Without these, a response with zero cases is indistinguishable between
    "no vehicle in frame", "vehicle seen but compliant" and "violation found but
    rejected" - which makes the service impossible to debug from the outside.
    """

    frames_scanned: int = 0
    vehicles_tracked: int = 0
    violations_raised: int = 0
    cases_created: int = 0
    cases_verified: int = 0
    cases_rejected: int = 0
    skipped_by_cooldown: int = 0
    imgsz: int | None = None

    def to_dict(self) -> dict:
        return {
            "frames_scanned": self.frames_scanned,
            "vehicles_tracked": self.vehicles_tracked,
            "violations_raised": self.violations_raised,
            "cases_created": self.cases_created,
            "cases_verified": self.cases_verified,
            "cases_rejected": self.cases_rejected,
            "skipped_by_cooldown": self.skipped_by_cooldown,
            "imgsz": self.imgsz,
        }


class TrafficViolationPipeline:
    """Run the eight-stage pipeline over frames or videos."""

    def __init__(
        self,
        cfg: Settings | None = None,
        detector: VehicleDetector | None = None,
        tracker: VehicleTracker | None = None,
        helmet_detector: HelmetDetector | None = None,
        plate_detector: PlateDetector | None = None,
        ocr: PlateOCR | None = None,
        rules: ViolationRuleEngine | None = None,
        evidence: EvidenceGenerator | None = None,
        verifier: VerificationEngine | None = None,
        store: ChallanStore | None = None,
    ) -> None:
        self.cfg = cfg or default_settings
        self.detector = detector or VehicleDetector(cfg=self.cfg)
        self.tracker = tracker or VehicleTracker(detector=self.detector, cfg=self.cfg)
        self.helmet_detector = helmet_detector or HelmetDetector(cfg=self.cfg, person_counter=self.detector)
        self.plate_detector = plate_detector or PlateDetector(cfg=self.cfg)
        self.ocr = ocr or PlateOCR(cfg=self.cfg)
        self.rules = rules or ViolationRuleEngine(cfg=self.cfg)
        self.evidence = evidence or EvidenceGenerator(cfg=self.cfg)
        self.verifier = verifier or VerificationEngine(cfg=self.cfg)
        self.store = store or ChallanStore(cfg=self.cfg)
        self._reported: dict[int, int] = {}
        self.stats = RunStats()
        self._lock = threading.Lock()

    # -- sessions ----------------------------------------------------------
    def begin_session(self) -> None:
        """Start an independent source (a new image, video or stream).

        The tracker and the per-track cooldown are *stateful*, so a shared
        pipeline must clear them between unrelated inputs - otherwise the second
        upload re-uses the first upload's ``track_id`` and the cooldown silently
        suppresses every subsequent case.
        """
        self._reported.clear()
        self.stats = RunStats()
        self.tracker.reset()

    # -- single frame ------------------------------------------------------
    def process_frame(
        self,
        frame: np.ndarray,
        gps: str | None = None,
        timestamp: datetime | str | None = None,
        frame_index: int = 0,
    ) -> list[dict[str, Any]]:
        """Run every stage for one frame and return the challan records created."""
        if frame is None or getattr(frame, "size", 0) == 0:
            return []

        # 1 + 2. detect vehicles and promote them to tracked ids
        self.stats.frames_scanned += 1
        if self.stats.imgsz is None:
            self.stats.imgsz = self.detector.resolve_imgsz(frame)
        tracked = self.tracker.update(frame)
        self.stats.vehicles_tracked += len(tracked)
        records: list[dict[str, Any]] = []

        for vehicle in tracked:
            if self._should_skip(vehicle.track_id, frame_index):
                self.stats.skipped_by_cooldown += 1
                continue

            # 3 + 4. helmet verdict, then the rules that depend on it
            helmet, violations = self.evaluate_vehicle(frame, vehicle)
            if not violations:
                continue
            self.stats.violations_raised += 1

            saved = self.build_case(frame, vehicle, helmet, violations[0], gps=gps, timestamp=timestamp)
            records.append(saved)
            self._reported[vehicle.track_id] = frame_index
            self.stats.cases_created += 1
            if saved["status"] == "VERIFIED":
                self.stats.cases_verified += 1
            else:
                self.stats.cases_rejected += 1

        return records

    # -- stages shared with the live stream --------------------------------
    def evaluate_vehicle(
        self,
        frame: np.ndarray,
        vehicle: TrackedVehicle,
    ) -> tuple[HelmetResult, list[ViolationEvent]]:
        """Stages 3 + 4: the helmet verdict and every violation it triggers.

        Split out from :meth:`process_frame` because the live stream needs the
        per-vehicle verdict to draw an overlay on *every* frame, while a stored
        challan (with its plate, OCR and evidence) is only built on demand.
        """
        helmet = self.helmet_detector.detect(frame, vehicle.bbox, vehicle.cls)
        return helmet, self.rules.evaluate(vehicle, helmet)

    def build_case(
        self,
        frame: np.ndarray,
        vehicle: TrackedVehicle,
        helmet: HelmetResult,
        violation: ViolationEvent,
        gps: str | None = None,
        timestamp: datetime | str | None = None,
    ) -> dict[str, Any]:
        """Stages 5-8 for one vehicle: plate, OCR, evidence, verification, storage.

        This is the only path that writes a challan, so a live preview can run
        the cheap stages continuously without filling the evidence directory.
        """
        vehicle_crop, _ = crop_region(frame, vehicle.bbox)
        plate = self.plate_detector.detect(vehicle_crop) if vehicle_crop is not None else None
        ocr_result = self._read_plate(vehicle_crop, plate) if plate is not None else None

        record: EvidenceRecord = self.evidence.generate(
            frame=frame,
            vehicle=vehicle,
            violation=violation,
            helmet=helmet,
            plate=plate,
            ocr=ocr_result,
            case_id=self.store.next_case_id(),
            gps=gps,
            timestamp=timestamp,
        )

        verdict = self.verifier.verify(record)
        record.status = verdict.status
        record.reasons = verdict.reasons
        return self.store.save(record.to_record())

    def _read_plate(self, vehicle_crop: np.ndarray, plate: PlateDetection) -> OCRResult | None:
        """Read the plate number, retrying a wider crop if the tight one fails.

        The crop is only trusted once it yields a format-valid reading, because
        the failure that matters here is a confident *partial* read: a box that
        clips the leading characters of the plate produces a wrong number that
        still looks like a number.  When nothing validates, the highest
        confidence attempt is kept so the challan records what was actually seen
        (the verifier rejects it, and a human reviewer can see why).
        """
        fallback: OCRResult | None = None
        for pad in (None, *PLATE_CROP_PADS):
            crop = self.plate_detector.crop_plate(vehicle_crop, plate, pad)
            if crop is None or getattr(crop, "size", 0) == 0:
                continue
            reading = self.ocr.read(crop)
            if reading is None:
                continue
            if reading.valid_format:
                return reading
            if reading.text and (fallback is None or reading.confidence > fallback.confidence):
                fallback = reading

        # Last resort: the box can be in the wrong place entirely - on real
        # footage ``plate.pt`` often finds nothing and the contour search then
        # invents a rectangle somewhere on the body. The whole vehicle is read as
        # well, but a reading from it is only accepted when it matches the plate
        # format, since a vehicle crop is full of other text (stickers, adverts,
        # a dealer name) that no box vouches for.
        whole = self.ocr.read(vehicle_crop)
        if whole is not None and whole.valid_format:
            return whole
        return fallback

    # -- whole video -------------------------------------------------------
    def process_video(
        self,
        video_path: str | Path,
        gps: str | None = None,
        max_frames: int | None = None,
        stride: int | None = None,
        start_time: datetime | None = None,
    ) -> list[dict[str, Any]]:
        """Stream a video file through the pipeline, one frame at a time.

        ``max_frames=None`` (default) scans the **whole** clip - truncating the
        scan is the classic reason a violation later in the footage is never
        found.  Use ``0`` for the same behaviour, or a positive count to cap it.
        """
        capture = cv2.VideoCapture(str(video_path))
        if not capture.isOpened():
            raise FileNotFoundError(f"Could not open video '{video_path}'")

        fps = capture.get(cv2.CAP_PROP_FPS) or 25.0
        start_time = start_time or datetime.now()
        stride = self.cfg.video_stride if stride is None else stride
        limit = self.cfg.video_max_frames if max_frames is None else max_frames
        if limit is not None and limit <= 0:
            limit = None
        self.begin_session()

        records: list[dict[str, Any]] = []
        index = 0
        try:
            while True:
                ok, frame = capture.read()
                if not ok:
                    break
                if limit is not None and index >= limit:
                    break
                if index % max(1, stride) == 0:
                    timestamp = start_time + timedelta(seconds=index / fps)
                    records.extend(self.process_frame(frame, gps=gps, timestamp=timestamp, frame_index=index))
                index += 1
        finally:
            capture.release()
        return records

    def process_image(
        self,
        image_path: str | Path,
        gps: str | None = None,
        timestamp: datetime | str | None = None,
    ) -> list[dict[str, Any]]:
        frame = cv2.imread(str(image_path))
        if frame is None:
            raise FileNotFoundError(f"Could not read image '{image_path}'")
        self.begin_session()
        return self.process_frame(frame, gps=gps, timestamp=timestamp)

    def run(self, frame: np.ndarray, gps: str | None = None, timestamp: datetime | str | None = None) -> list[dict[str, Any]]:
        """Process a standalone frame as its own session (used by the API)."""
        self.begin_session()
        return self.process_frame(frame, gps=gps, timestamp=timestamp)

    # -- helpers -----------------------------------------------------------
    def _should_skip(self, track_id: int, frame_index: int) -> bool:
        last = self._reported.get(track_id)
        if last is None or frame_index < last:
            # Never suppress a track that was last seen "in the future": that
            # means a new/rewound source re-using the same track id.
            return False
        return (frame_index - last) < self.cfg.track_cooldown_frames

    def reset(self) -> None:
        """Alias for :meth:`begin_session` (kept for readability at call sites)."""
        self.begin_session()

    def lock(self) -> threading.Lock:
        """Lock guarding the stateful stages (tracker + cooldown map).

        Hold it around a whole analysis so two concurrent requests cannot
        interleave frames into the same tracker state.
        """
        return self._lock

    @staticmethod
    def describe() -> list[dict[str, str]]:
        """The stage-by-stage input/output contract."""
        return STAGES


_pipeline_lock = threading.Lock()
_pipeline: TrafficViolationPipeline | None = None


def get_pipeline() -> TrafficViolationPipeline:
    """Process-wide singleton so model weights load exactly once."""
    global _pipeline
    if _pipeline is None:
        with _pipeline_lock:
            if _pipeline is None:
                _pipeline = TrafficViolationPipeline()
    return _pipeline
