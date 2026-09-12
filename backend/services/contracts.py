"""Data contracts for every stage of the TrafficEye AI pipeline.

Each stage of the pipeline has an explicit input/output contract.  Keeping
those contracts in one module makes the hand-offs auditable and lets judges
(and future services) see exactly which features flow between models::

    Video -> Vehicle Detector -> Vehicle Tracker -> Violation Detector
          -> Plate Detector -> OCR -> Evidence Generator -> Verification Engine
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

BBox = tuple[int, int, int, int]  # x1, y1, x2, y2


def _bbox(values: Any) -> list[int]:
    return [int(round(v)) for v in values]


# --------------------------------------------------------------------------- #
# 1. Vehicle detector (YOLO11)
# --------------------------------------------------------------------------- #
@dataclass
class VehicleDetection:
    """Output of the vehicle detector. Input: frame ``(640, 640, 3)`` RGB."""

    cls: str
    confidence: float
    bbox: BBox

    def to_dict(self) -> dict:
        return {
            "class": self.cls,
            "confidence": round(float(self.confidence), 4),
            "bbox": _bbox(self.bbox),
        }


# --------------------------------------------------------------------------- #
# 2. Vehicle tracker (ByteTrack)
# --------------------------------------------------------------------------- #
@dataclass
class TrackedVehicle:
    """Detections promoted to stable identities with a ``track_id``."""

    track_id: int
    cls: str
    confidence: float
    bbox: BBox

    def to_dict(self) -> dict:
        return {
            "track_id": int(self.track_id),
            "class": self.cls,
            "confidence": round(float(self.confidence), 4),
            "bbox": _bbox(self.bbox),
        }


# --------------------------------------------------------------------------- #
# 3. Helmet detection
# --------------------------------------------------------------------------- #
@dataclass
class HelmetResult:
    """Helmet verdict for a single tracked vehicle crop."""

    wearing: bool
    confidence: float
    method: str = "model"  # "model" | "heuristic"
    rider_count: int = 1

    def to_dict(self) -> dict:
        return {
            "helmet": bool(self.wearing),
            "confidence": round(float(self.confidence), 4),
            "method": self.method,
            "riders": int(self.rider_count),
        }


# --------------------------------------------------------------------------- #
# 4. Violation rule engine
# --------------------------------------------------------------------------- #
@dataclass
class ViolationEvent:
    violation: str
    track_id: int
    vehicle_type: str
    confidence: float
    detail: str = ""

    def to_dict(self) -> dict:
        return {
            "violation": self.violation,
            "track_id": int(self.track_id),
            "vehicle_type": self.vehicle_type,
            "confidence": round(float(self.confidence), 4),
            "detail": self.detail,
        }


# --------------------------------------------------------------------------- #
# 5. Number plate detection
# --------------------------------------------------------------------------- #
@dataclass
class PlateDetection:
    plate_bbox: BBox
    confidence: float
    method: str = "model"  # "model" | "heuristic"

    def to_dict(self) -> dict:
        return {
            "plate_bbox": _bbox(self.plate_bbox),
            "confidence": round(float(self.confidence), 4),
            "method": self.method,
        }


# --------------------------------------------------------------------------- #
# 6. OCR (EasyOCR / PaddleOCR)
# --------------------------------------------------------------------------- #
@dataclass
class OCRResult:
    text: str
    confidence: float
    engine: str
    raw_text: str = ""
    valid_format: bool = False

    def to_dict(self) -> dict:
        return {
            "text": self.text,
            "confidence": round(float(self.confidence), 4),
            "engine": self.engine,
            "raw_text": self.raw_text,
            "valid_format": bool(self.valid_format),
        }


# --------------------------------------------------------------------------- #
# 8. Verification engine
# --------------------------------------------------------------------------- #
@dataclass
class VerificationResult:
    status: str  # VERIFIED | REJECTED
    reasons: list[str] = field(default_factory=list)
    scores: dict[str, float] = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {
            "status": self.status,
            "reasons": list(self.reasons),
            "scores": {k: round(float(v), 4) for k, v in self.scores.items()},
        }


# --------------------------------------------------------------------------- #
# 7. Evidence generator -> final DB record
# --------------------------------------------------------------------------- #
@dataclass
class EvidenceRecord:
    """Everything needed to produce a challan, plus audit metadata."""

    case_id: str
    track_id: int
    vehicle_type: str
    violation: str
    plate: str
    gps: str
    time: str
    proof: str
    status: str = "PENDING"
    crop: str | None = None
    plate_image: str | None = None
    proof_url: str | None = None
    crop_url: str | None = None
    frame_url: str | None = None
    plate_image_url: str | None = None
    confidences: dict[str, float] = field(default_factory=dict)
    helmet: dict | None = None
    reasons: list[str] = field(default_factory=list)

    def to_record(self) -> dict:
        """The exact shape stored in the final challan database record."""
        return {
            "case_id": self.case_id,
            "vehicle_type": self.vehicle_type,
            "plate": self.plate,
            "violation": self.violation,
            "gps": self.gps,
            "time": self.time,
            "status": self.status,
            "proof": self.proof,
            "crop": self.crop,
            "plate_image": self.plate_image,
            # Browser-friendly paths served by the API's /evidence mount.
            "proof_url": self.proof_url,
            # Zoomed view of the vehicle; the readable view of the proof.
            "crop_url": self.crop_url,
            # The untouched input frame, so a reviewer can confirm that the
            # annotated proof came from the media they uploaded.
            "frame_url": self.frame_url,
            "plate_image_url": self.plate_image_url,
            "track_id": int(self.track_id),
            "confidences": {k: round(float(v), 4) for k, v in self.confidences.items()},
            "helmet": self.helmet,
            "reasons": list(self.reasons),
        }
