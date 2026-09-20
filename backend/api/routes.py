"""HTTP API for the TrafficEye AI pipeline.

Endpoints
    GET  /api/v1/pipeline            - the eight-stage input/output contract
    POST /api/v1/analyze/frame       - run the pipeline on one uploaded image
    POST /api/v1/analyze/video       - run the pipeline on an uploaded video
    GET  /api/v1/challans            - list challan records
    GET  /api/v1/challans/{case_id}  - fetch a single challan
"""
from __future__ import annotations

import uuid
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
from fastapi import APIRouter, Depends, File, Form, HTTPException, UploadFile
from pydantic import BaseModel

from api.auth import require_role
from config import UPLOADS_DIR
from services.pipeline import TrafficViolationPipeline, get_pipeline
from services.storage import get_store

router = APIRouter(prefix="/api/v1", tags=["pipeline"])

VIDEO_SUFFIXES = {".mp4", ".avi", ".mov", ".mkv", ".webm"}


class ReviewRequest(BaseModel):
    """An officer's decision on a challan."""

    decision: str  # approve | reject
    note: str = ""


@router.get("/pipeline")
def describe_pipeline() -> dict:
    """Return the data contract for every stage (judge/interview friendly)."""
    return {
        "stages": TrafficViolationPipeline.describe(),
        # Whether plates can actually be read. Without this a client cannot tell
        # "the detector found nothing" from "every case is being rejected because
        # no OCR engine works", which look identical in the violations list.
        "ocr": get_pipeline().ocr.availability(),
    }


@router.post("/analyze/frame")
def analyze_frame(
    file: UploadFile = File(..., description="Traffic image to analyse"),
    gps: str | None = Form(None),
    timestamp: str | None = Form(None),
) -> dict:
    """Run the full pipeline on a single frame."""
    data = file.file.read()
    frame = _decode_image(data)
    if frame is None:
        raise HTTPException(status_code=400, detail="Uploaded file is not a decodable image")

    when: datetime | str | None = timestamp or None
    pipeline = get_pipeline()
    # Each upload is an independent source: without a fresh session the tracker
    # re-uses the previous request's ids and the cooldown hides every case.
    with pipeline.lock():
        records = pipeline.run(frame, gps=gps, timestamp=when)
        summary = pipeline.stats.to_dict()
    cases = [_with_evidence_availability(r) for r in records]
    return {"cases": cases, "count": len(cases), "summary": summary}


@router.post("/analyze/video")
def analyze_video(
    file: UploadFile = File(..., description="Traffic video to analyse"),
    gps: str | None = Form(None),
    max_frames: int = Form(0, description="0 = scan the entire video"),
    stride: int = Form(2),
) -> dict:
    """Run the pipeline over an uploaded video (sampled every ``stride`` frames)."""
    suffix = Path(file.filename or "").suffix.lower()
    if suffix and suffix not in VIDEO_SUFFIXES:
        raise HTTPException(status_code=400, detail=f"Unsupported video type '{suffix}'")

    UPLOADS_DIR.mkdir(parents=True, exist_ok=True)
    target = UPLOADS_DIR / f"{uuid.uuid4().hex}{suffix or '.mp4'}"
    target.write_bytes(file.file.read())
    # The upload is kept on disk for auditing by the challan reviewer.
    pipeline = get_pipeline()
    with pipeline.lock():
        records = pipeline.process_video(
            target,
            gps=gps,
            max_frames=(max_frames or None),
            stride=max(1, stride),
        )
        summary = pipeline.stats.to_dict()
    cases = [_with_evidence_availability(r) for r in records]
    return {"cases": cases, "count": len(cases), "source": target.name, "summary": summary}


@router.get("/challans")
def list_challans(
    limit: int = 100,
    status: str | None = None,
    _: dict = Depends(require_role("super_admin", "traffic_officer", "analyst")),
) -> dict:
    """List stored challans, newest ids first is not guaranteed - ordered by case id."""
    records = [_with_evidence_availability(r) for r in get_store().list(limit=limit, status=status)]
    return {"records": records, "count": len(records)}


@router.get("/challans/{case_id}")
def get_challan(
    case_id: str,
    _: dict = Depends(require_role("super_admin", "traffic_officer", "analyst")),
) -> dict:
    record = get_store().get(case_id)
    if record is None:
        raise HTTPException(status_code=404, detail=f"Case '{case_id}' not found")
    return _with_evidence_availability(record)


@router.post("/challans/{case_id}/review")
def review_challan(
    case_id: str,
    body: ReviewRequest,
    principal: dict = Depends(require_role("super_admin", "traffic_officer")),
) -> dict:
    """Approve or reject a challan.

    The platform never issues a fine on its own: a case detected by the models is
    only enforceable after a traffic officer or admin records a decision here.
    """
    decision = body.decision.strip().lower()
    if decision not in ("approve", "reject"):
        raise HTTPException(status_code=400, detail="decision must be 'approve' or 'reject'")

    store = get_store()
    previous = store.get(case_id)
    if previous is None:
        raise HTTPException(status_code=404, detail=f"Case '{case_id}' not found")

    updated = store.review(case_id, decision, reviewer=str(principal.get("email", "unknown")), note=body.note)
    assert updated is not None  # checked immediately above
    return {
        "case_id": case_id,
        "status": updated["status"],
        "previous_status": previous.get("status"),
    }


def _with_evidence_availability(record: dict) -> dict:
    """Flag which evidence files actually exist on disk.

    The database and the evidence directory can drift apart - files pruned for
    disk space, a case copied between machines, a cleared ``evidence/`` folder -
    and a record pointing at a missing JPEG renders as a broken image in the
    review UI instead of an obvious "evidence missing".
    """
    enriched = dict(record)
    for field, flag in (
        ("proof", "proof_available"),
        ("crop", "crop_available"),
        ("plate_image", "plate_image_available"),
    ):
        path = record.get(field)
        enriched[flag] = bool(path) and Path(path).exists()

    # The untouched input frame lives beside the proof, so it can be recovered
    # even for records written before ``frame_url`` existed.
    proof_path = record.get("proof")
    frame_path = Path(proof_path).parent / "frame.jpg" if proof_path else None
    enriched["frame_available"] = bool(frame_path) and frame_path.exists()
    if not enriched.get("frame_url") and enriched["frame_available"]:
        enriched["frame_url"] = f"/evidence/{frame_path.parent.name}/frame.jpg"
    return enriched


def _decode_image(data: bytes) -> np.ndarray | None:
    if not data:
        return None
    buffer = np.frombuffer(data, dtype=np.uint8)
    frame = cv2.imdecode(buffer, cv2.IMREAD_COLOR)
    return frame if frame is not None and frame.size > 0 else None
