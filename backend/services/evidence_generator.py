"""Stage 7 - Evidence generator.

Input contract
    the merged outputs of every previous stage::

        {"track_id": 17, "plate": "MH17AB1234", "violation": "NO_HELMET",
         "gps": "19.78,74.47", "time": "10:35 AM"}

Output contract
    ``{"case_id": "CASE001", "plate": "MH17AB1234", "violation": "NO_HELMET",
       "proof": "proof.jpg"}``

Three files are written per case so a reviewer can tell what the model saw:

``proof.jpg``
    the whole frame with the vehicle box, the violation label and the plate
    box drawn on it - the untampered context.
``crop.jpg``
    the same annotations zoomed onto the vehicle, so the violation is legible
    even when the vehicle is a few hundred pixels inside a 4K frame.
``frame.jpg``
    the untouched frame, kept for audit.

Every write is checked: ``cv2.imwrite`` returns ``False`` instead of raising
for unreadable paths, unsupported extensions and read-only volumes, which is
the classic way a case ends up pointing at a proof image that does not exist.
"""
from __future__ import annotations

import logging
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

from config import EVIDENCE_DIR, Settings, settings as default_settings
from services.contracts import BBox, EvidenceRecord, HelmetResult, OCRResult, PlateDetection, TrackedVehicle, ViolationEvent

logger = logging.getLogger(__name__)

LABEL_COLORS = {
    "NO_HELMET": (0, 0, 255),
    "TRIPLE_RIDING": (0, 140, 255),
}
DEFAULT_COLOR = (255, 0, 0)
PLATE_COLOR = (0, 255, 255)
TIME_FORMAT = "%Y-%m-%d %H:%M"

#: Padding around the vehicle box when rendering ``crop.jpg``.
CROP_PAD = 0.35
#: ``crop.jpg`` is grown to at least this many pixels on its longest side so a
#: distant vehicle is still identifiable, but never magnified more than this.
CROP_MIN_SIDE = 480
CROP_MAX_ZOOM = 4.0
#: ``proof.jpg`` / ``crop.jpg`` are downscaled past this width to keep the
#: evidence small enough to serve inline. 0 disables the cap.
MAX_WIDTH = 1600


def write_image(path: Path, image: np.ndarray) -> Path:
    """Write ``image`` to ``path``, raising if OpenCV refuses.

    ``cv2.imwrite`` signals failure with a ``False`` return value rather than an
    exception, so an unchecked call silently leaves the case record pointing at
    a file that was never created.
    """
    if image is None or getattr(image, "size", 0) == 0:
        raise OSError(f"refusing to write an empty evidence image to '{path}'")
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        written = cv2.imwrite(str(path), image)
    except cv2.error as exc:  # pragma: no cover - depends on the local OpenCV build
        raise OSError(f"OpenCV failed to encode the evidence image '{path}': {exc}") from exc
    if not written or not path.exists() or path.stat().st_size == 0:
        raise OSError(
            f"could not write the evidence image to '{path}' - check the directory is writable "
            "and the extension is a format OpenCV can encode"
        )
    return path


class EvidenceGenerator:
    """Build the proof image + case record for a single violation."""

    def __init__(self, output_dir: Path | None = None, cfg: Settings | None = None) -> None:
        self.cfg = cfg or default_settings
        self.output_dir = Path(output_dir) if output_dir else self.cfg.evidence_dir
        self.output_dir.mkdir(parents=True, exist_ok=True)

    def generate(
        self,
        frame: np.ndarray,
        vehicle: TrackedVehicle,
        violation: ViolationEvent,
        helmet: HelmetResult | None = None,
        plate: PlateDetection | None = None,
        ocr: OCRResult | None = None,
        case_id: str | None = None,
        gps: str | None = None,
        timestamp: datetime | str | None = None,
    ) -> EvidenceRecord:
        case_id = case_id or self._fallback_case_id()
        case_dir = self._new_case_dir(case_id)
        case_dir.mkdir(parents=True, exist_ok=True)
        # The URL is keyed on the real directory, which may carry a suffix when
        # the case id was reused - see :meth:`_new_case_dir`.
        slug = case_dir.name

        proof_path = case_dir / "proof.jpg"
        crop_path = case_dir / "crop.jpg"
        self._render_evidence(frame, vehicle, violation, helmet, plate, case_id, proof_path, crop_path)

        plate_image_path: str | None = None
        plate_crop = self._plate_crop(frame, vehicle, plate)
        if plate_crop is not None:
            plate_image_path = str(case_dir / "plate.jpg")
            write_image(Path(plate_image_path), plate_crop)

        # URLs are derived from the case id so any front-end can render the
        # proof without knowing where the server stores its files.
        record = EvidenceRecord(
            case_id=case_id,
            track_id=vehicle.track_id,
            vehicle_type=vehicle.cls,
            violation=violation.violation,
            plate=(ocr.text if ocr else "") or "",
            gps=gps or self.cfg.default_gps,
            time=self._format_time(timestamp),
            proof=str(proof_path),
            crop=str(crop_path),
            plate_image=plate_image_path,
            proof_url=f"/evidence/{slug}/proof.jpg",
            crop_url=f"/evidence/{slug}/crop.jpg",
            frame_url=f"/evidence/{slug}/frame.jpg",
            plate_image_url=f"/evidence/{slug}/plate.jpg" if plate_image_path else None,
            helmet=helmet.to_dict() if helmet else None,
            confidences={
                "vehicle": vehicle.confidence,
                "helmet": helmet.confidence if helmet else 0.0,
                "plate": plate.confidence if plate else 0.0,
                "ocr": ocr.confidence if ocr else 0.0,
            },
        )
        return record

    # -- case directories --------------------------------------------------
    def _new_case_dir(self, case_id: str) -> Path:
        """A fresh directory for ``case_id`` that never overwrites another case.

        Case ids restart at ``CASE001`` whenever the challan database is cleared
        (a fresh checkout, a reset, a deleted ``challans.db``). Keying the
        evidence directory on the id alone therefore silently destroyed the
        previous case's images and made ``/evidence/CASE001/proof.jpg`` serve a
        *different* photo over time - which reads as "the proof is not my image".
        A suffixed directory keeps every case's evidence intact and every URL
        pointing at exactly one image.
        """
        candidate = self.output_dir / _slugify(case_id)
        suffix = 2
        while candidate.exists():
            candidate = self.output_dir / f"{_slugify(case_id)}-{suffix}"
            suffix += 1
        return candidate

    # -- rendering ---------------------------------------------------------
    def _render_evidence(
        self,
        frame: np.ndarray,
        vehicle: TrackedVehicle,
        violation: ViolationEvent,
        helmet: HelmetResult | None,
        plate: PlateDetection | None,
        case_id: str,
        proof_path: Path,
        crop_path: Path,
    ) -> None:
        """Draw the annotations once, then save the full frame and the zoom."""
        canvas = frame.copy() if frame is not None and getattr(frame, "size", 0) else np.zeros((480, 640, 3), dtype=np.uint8)
        color = LABEL_COLORS.get(violation.violation, DEFAULT_COLOR)

        self._draw_box(canvas, vehicle.bbox, color)
        self._draw_label(
            canvas,
            f"#{vehicle.track_id} {vehicle.cls} {violation.violation}",
            (vehicle.bbox[0], vehicle.bbox[1] - 8),
            color,
        )
        if helmet is not None:
            helmet_text = "helmet: yes" if helmet.wearing else "helmet: NO"
            self._draw_label(canvas, f"{helmet_text} ({helmet.method})", (vehicle.bbox[0], vehicle.bbox[3] + 16), color)

        plate_box = self._absolute_plate_box(vehicle, plate)
        if plate_box is not None:
            self._draw_box(canvas, plate_box, PLATE_COLOR)
            self._draw_label(canvas, "plate", (plate_box[0], plate_box[1] - 8), PLATE_COLOR, scale=0.45)

        # Case id + capture time make the image self-describing once it leaves
        # the database (a reviewer only sees the JPEG).
        self._draw_label(canvas, f"{case_id}  {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}", (8, 20), (255, 255, 255))

        write_image(proof_path, self._downscale(canvas))
        write_image(crop_path, self._crop_evidence(canvas, vehicle.bbox))
        # Also keep the untampered frame for audit purposes.
        write_image(proof_path.parent / "frame.jpg", frame if frame is not None else canvas)

    @staticmethod
    def _downscale(image: np.ndarray, max_width: int = MAX_WIDTH) -> np.ndarray:
        if max_width and image.shape[1] > max_width:
            scale = max_width / float(image.shape[1])
            return cv2.resize(image, (max_width, max(1, int(round(image.shape[0] * scale)))), interpolation=cv2.INTER_AREA)
        return image

    def _crop_evidence(self, canvas: np.ndarray, bbox: BBox) -> np.ndarray:
        """Zoom onto the vehicle so the annotation survives any frame size."""
        x1, y1, x2, y2 = self._padded_roi(bbox, canvas.shape)
        crop = canvas[y1:y2, x1:x2].copy()
        longest = max(crop.shape[0], crop.shape[1])
        if 0 < longest < CROP_MIN_SIDE:
            factor = min(CROP_MIN_SIDE / float(longest), CROP_MAX_ZOOM)
            crop = cv2.resize(
                crop,
                (max(1, int(round(crop.shape[1] * factor))), max(1, int(round(crop.shape[0] * factor)))),
                interpolation=cv2.INTER_CUBIC,
            )
        return self._downscale(crop)

    @staticmethod
    def _padded_roi(bbox: BBox, shape: tuple[int, ...]) -> tuple[int, int, int, int]:
        """A vehicle box grown by :data:`CROP_PAD`, clipped to the frame."""
        height, width = shape[:2]
        x1, y1, x2, y2 = (float(v) for v in bbox)
        box_w, box_h = max(1.0, x2 - x1), max(1.0, y2 - y1)
        # Extra headroom on top so the label drawn above the box is included.
        roi_x1 = int(max(0, x1 - box_w * CROP_PAD))
        roi_x2 = int(min(width, x2 + box_w * CROP_PAD))
        roi_y1 = int(max(0, y1 - box_h * CROP_PAD - 28))
        roi_y2 = int(min(height, y2 + box_h * CROP_PAD))
        if roi_x2 <= roi_x1 or roi_y2 <= roi_y1:
            return 0, 0, width, height
        return roi_x1, roi_y1, roi_x2, roi_y2

    @staticmethod
    def _absolute_plate_box(vehicle: TrackedVehicle, plate: PlateDetection | None) -> BBox | None:
        """The plate box is relative to the vehicle crop; lift it to frame space."""
        if plate is None:
            return None
        vx1, vy1, _, _ = (int(v) for v in vehicle.bbox)
        px1, py1, px2, py2 = (int(v) for v in plate.plate_bbox)
        box = (vx1 + px1, vy1 + py1, vx1 + px2, vy1 + py2)
        if box[2] <= box[0] or box[3] <= box[1]:
            return None
        return box

    @staticmethod
    def _draw_box(canvas: np.ndarray, bbox: BBox, color: tuple[int, int, int], thickness: int = 2) -> None:
        x1, y1, x2, y2 = (int(v) for v in bbox)
        cv2.rectangle(canvas, (x1, y1), (x2, y2), color, thickness)

    @staticmethod
    def _draw_label(
        canvas: np.ndarray,
        text: str,
        origin: tuple[int, int],
        color: tuple[int, int, int],
        scale: float = 0.55,
    ) -> None:
        height, width = canvas.shape[:2]
        baseline = max(14, min(int(origin[1]), height - 4))
        # Keep the label inside the frame instead of letting it run off an edge.
        text_width = int(cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, 1)[0][0])
        x = min(max(0, int(origin[0])), max(0, width - text_width - 2))
        cv2.putText(canvas, text, (x, baseline), cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(canvas, text, (x, baseline), cv2.FONT_HERSHEY_SIMPLEX, scale, color, 1, cv2.LINE_AA)

    def _plate_crop(self, frame: np.ndarray, vehicle: TrackedVehicle, plate: PlateDetection | None) -> np.ndarray | None:
        if plate is None or frame is None or getattr(frame, "size", 0) == 0:
            return None
        box = self._absolute_plate_box(vehicle, plate)
        if box is None:
            return None
        height, width = frame.shape[:2]
        x1, y1 = max(0, box[0]), max(0, box[1])
        x2, y2 = min(width, box[2]), min(height, box[3])
        if x2 <= x1 or y2 <= y1:
            return None
        return frame[y1:y2, x1:x2]

    @staticmethod
    def _format_time(timestamp: datetime | str | None) -> str:
        if isinstance(timestamp, datetime):
            return timestamp.strftime(TIME_FORMAT)
        if isinstance(timestamp, str) and timestamp:
            return timestamp
        return datetime.now().strftime(TIME_FORMAT)

    @staticmethod
    def _fallback_case_id() -> str:
        return f"CASE{datetime.now().strftime('%H%M%S%f')[:6]}"


def _slugify(case_id: str) -> str:
    """Restrict a case id to characters that are safe in a path and a URL."""
    cleaned = "".join(ch if ch.isalnum() or ch in "-_." else "_" for ch in case_id).strip("._")
    return cleaned[:80] or "CASE"
