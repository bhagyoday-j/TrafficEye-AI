"""Stage 8 - Verification engine.

Input contract
    ``{"helmet_conf": 0.96, "plate_conf": 0.95, "vehicle_conf": 0.97}``

Output contract
    ``{"status": "VERIFIED"}`` or ``{"status": "REJECTED"}``

Every confidence score must clear a per-stage threshold and the plate must match
the canonical format; otherwise the case is rejected with machine-readable
reasons instead of issuing a false challan.
"""
from __future__ import annotations

from config import Settings, settings as default_settings
from services.contracts import EvidenceRecord, VerificationResult
from services.ocr import PLATE_PATTERN


class VerificationEngine:
    """Multi-signal confidence gate applied before a challan is issued."""

    def __init__(
        self,
        min_vehicle_conf: float | None = None,
        min_helmet_conf: float | None = None,
        min_plate_conf: float | None = None,
        require_plate_format: bool = True,
        cfg: Settings | None = None,
    ) -> None:
        self.cfg = cfg or default_settings
        self.min_vehicle_conf = self.cfg.verify_vehicle_conf if min_vehicle_conf is None else min_vehicle_conf
        self.min_helmet_conf = self.cfg.verify_helmet_conf if min_helmet_conf is None else min_helmet_conf
        self.min_plate_conf = self.cfg.verify_plate_conf if min_plate_conf is None else min_plate_conf
        self.require_plate_format = require_plate_format

    def verify(self, record: EvidenceRecord) -> VerificationResult:
        scores = dict(record.confidences)
        reasons: list[str] = []

        vehicle_conf = float(scores.get("vehicle", 0.0))
        helmet_conf = float(scores.get("helmet", 0.0))
        plate_conf = float(scores.get("plate", 0.0))

        if vehicle_conf < self.min_vehicle_conf:
            reasons.append(f"vehicle confidence {vehicle_conf:.2f} < {self.min_vehicle_conf:.2f}")
        if helmet_conf < self.min_helmet_conf:
            reasons.append(f"helmet confidence {helmet_conf:.2f} < {self.min_helmet_conf:.2f}")
        if plate_conf < self.min_plate_conf:
            reasons.append(f"plate confidence {plate_conf:.2f} < {self.min_plate_conf:.2f}")

        plate = (record.plate or "").strip().upper()
        if not plate:
            reasons.append("plate not recognised")
        elif self.require_plate_format and not PLATE_PATTERN.match(plate):
            reasons.append(f"plate '{plate}' does not match standard format")

        status = "VERIFIED" if not reasons else "REJECTED"
        return VerificationResult(
            status=status,
            reasons=reasons,
            scores={
                "vehicle": vehicle_conf,
                "helmet": helmet_conf,
                "plate": plate_conf,
                "ocr": float(scores.get("ocr", 0.0)),
            },
        )
