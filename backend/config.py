"""Central configuration for the TrafficEye AI pipeline.

All tunables (weights, thresholds, paths) live here so every stage of the
pipeline reads from a single source of truth.  Values can be overridden with
environment variables (loaded from ``backend/.env``).
"""
from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

# --------------------------------------------------------------------------- #
# Paths
# --------------------------------------------------------------------------- #
BASE_DIR = Path(__file__).resolve().parent
load_dotenv(BASE_DIR / ".env")

MODELS_DIR = BASE_DIR / "models"
UPLOADS_DIR = BASE_DIR / "uploads"
EVIDENCE_DIR = BASE_DIR / "evidence"
DATABASE_DIR = BASE_DIR / "database"
CHALLANS_DIR = DATABASE_DIR / "challans"
CHALLAN_DB_PATH = CHALLANS_DIR / "challans.db"


def _ensure_dirs() -> None:
    for directory in (MODELS_DIR, UPLOADS_DIR, EVIDENCE_DIR, CHALLANS_DIR):
        directory.mkdir(parents=True, exist_ok=True)


_ensure_dirs()


def _first_existing(*candidates: Path) -> Path | None:
    """Return the first candidate that exists on disk (``None`` otherwise)."""
    for candidate in candidates:
        if candidate.exists():
            return candidate
    return None


def _env_float(name: str, default: float) -> float:
    try:
        return float(os.getenv(name, default))
    except (TypeError, ValueError):
        return default


# --------------------------------------------------------------------------- #
# Settings
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class Settings:
    """Runtime settings resolved from disk + environment."""

    # --- model weights -----------------------------------------------------
    vehicle_weights: Path
    helmet_weights: Path | None
    plate_weights: Path | None

    # --- detection ---------------------------------------------------------
    vehicle_conf: float = 0.35
    vehicle_iou: float = 0.45
    # 0 = auto: scale inference with the frame size so small/distant vehicles in
    # 1080p phone video survive detection. A positive value pins it.
    imgsz: int = 0
    imgsz_max: int = 960
    device: str | None = None

    # --- tracking (ByteTrack ships with ultralytics) -----------------------
    tracker_config: str = "bytetrack.yaml"
    track_cooldown_frames: int = 150

    # --- video scanning ----------------------------------------------------
    # 0 = scan the whole video (a truncated scan is the classic reason a
    # violation later in the clip is never found).
    video_max_frames: int = 0
    video_stride: int = 2

    # --- helmet detection --------------------------------------------------
    # The checkpoint is only trusted as a *detector* here; final acceptance is
    # gated by verify_helmet_conf, so a modest threshold raises recall without
    # issuing weak challans.
    helmet_conf: float = 0.30
    helmet_imgsz: int = 0  # 0 = use the checkpoint's own inference resolution
    # Grow the vehicle box before handing it to the helmet model: a bare bike
    # crop letterboxes the rider's head down to a few pixels and the checkpoint
    # then finds nothing at all.
    helmet_pad: float = 0.30
    # Also run the helmet model over the whole frame, so vehicles that are tiny
    # in a wide shot can still be judged. Costs one extra pass per vehicle.
    helmet_frame_scan: bool = True

    # --- plate detection ---------------------------------------------------
    # Reporting floor for the classical contour fallback, which is only used when
    # no checkpoint is installed or the checkpoint finds nothing.  A checkpoint's
    # own box is never filtered by this: it is asked down to a much lower floor
    # and always wins, because the heuristic scores guesses generously enough to
    # outrank - and clear verification over - a genuine weak detection.
    plate_conf: float = 0.40
    plate_imgsz: int = 0  # 0 = use the checkpoint's own inference resolution

    # --- OCR ---------------------------------------------------------------
    ocr_engine: str = "auto"  # auto | paddleocr | easyocr | none
    ocr_min_chars: int = 6
    #: Enlarge a crop to at least this many pixels on its longest side before
    #: recognition. PaddleOCR scales its input *down* to its detection limit and
    #: never up, so a plate arriving at 50 px stays 50 px and reads as noise -
    #: this is the standard ANPR pre-step. Real plates in a 720p frame arrive
    #: around 50x20 px, which is why it matters. 0 disables it.
    ocr_min_side: int = 320

    # --- verification thresholds ------------------------------------------
    verify_vehicle_conf: float = 0.50
    verify_helmet_conf: float = 0.60
    # Minimum *OCR* confidence for the plate stage - the reader's certainty about
    # the text, not the plate detector's certainty about the box.  Deliberately so:
    # the bundled checkpoint scores ~0.40 on a clean plate that the reader returns
    # exactly at 0.97, so gating on the detector rejected correct reads.  A plate
    # box must still be located, and the format check still applies.
    verify_plate_conf: float = 0.60

    # --- live capture ------------------------------------------------------
    # Store a challan as soon as a violation is confirmed on the live stream,
    # instead of waiting for someone to click the vehicle.
    live_auto_capture: bool = True
    #: Consecutive violating frames a track must hold before it is captured. The
    #: helmet verdict is cached and refreshed every few frames, so a single frame
    #: that reads as a violation is not enough to issue a challan.
    live_confirm_frames: int = 3

    # --- evidence ----------------------------------------------------------
    default_gps: str = "0.000000,0.000000"

    # --- storage -----------------------------------------------------------
    supabase_url: str | None = None
    supabase_key: str | None = None

    @property
    def challan_db_path(self) -> Path:
        return CHALLAN_DB_PATH

    @property
    def evidence_dir(self) -> Path:
        return EVIDENCE_DIR

    @classmethod
    def from_env(cls) -> "Settings":
        vehicle_weights = _first_existing(
            MODELS_DIR / os.getenv("VEHICLE_WEIGHTS", "yolo11n.pt"),
            BASE_DIR / "yolo11n.pt",
            MODELS_DIR / "yolo11s.pt",
        )
        if vehicle_weights is None:
            # Keep a path *inside* the weights directory even when the file is
            # missing, so the error is explicit at load time and every resolved
            # weight still lives in one place.
            vehicle_weights = MODELS_DIR / os.getenv("VEHICLE_WEIGHTS", "yolo11n.pt")

        helmet_weights = _first_existing(
            MODELS_DIR / os.getenv("HELMET_WEIGHTS", "helmet.pt"),
            MODELS_DIR / "helmet_yolo11.pt",
            MODELS_DIR / "yolo11n-helmet.pt",
        )
        plate_weights = _first_existing(
            MODELS_DIR / os.getenv("PLATE_WEIGHTS", "plate.pt"),
            MODELS_DIR / "number_plate.pt",
            MODELS_DIR / "license_plate.pt",
        )

        return cls(
            vehicle_weights=vehicle_weights,
            helmet_weights=helmet_weights,
            plate_weights=plate_weights,
            vehicle_conf=_env_float("VEHICLE_CONF", 0.35),
            vehicle_iou=_env_float("VEHICLE_IOU", 0.45),
            imgsz=int(_env_float("IMGSZ", 0)),
            imgsz_max=int(_env_float("IMGSZ_MAX", 960)),
            device=os.getenv("DEVICE") or None,
            tracker_config=os.getenv("TRACKER_CONFIG", "bytetrack.yaml"),
            track_cooldown_frames=int(_env_float("TRACK_COOLDOWN_FRAMES", 150)),
            video_max_frames=int(_env_float("VIDEO_MAX_FRAMES", 0)),
            video_stride=int(_env_float("VIDEO_STRIDE", 2)),
            helmet_conf=_env_float("HELMET_CONF", 0.30),
            helmet_imgsz=int(_env_float("HELMET_IMGSZ", 0)),
            helmet_pad=_env_float("HELMET_PAD", 0.30),
            helmet_frame_scan=os.getenv("HELMET_FRAME_SCAN", "1").strip().lower() not in ("0", "false", "no"),
            plate_conf=_env_float("PLATE_CONF", 0.40),
            plate_imgsz=int(_env_float("PLATE_IMGSZ", 0)),
            ocr_engine=os.getenv("OCR_ENGINE", "auto"),
            ocr_min_side=int(_env_float("OCR_MIN_SIDE", 320)),
            verify_vehicle_conf=_env_float("VERIFY_VEHICLE_CONF", 0.50),
            verify_helmet_conf=_env_float("VERIFY_HELMET_CONF", 0.60),
            verify_plate_conf=_env_float("VERIFY_PLATE_CONF", 0.60),
            live_auto_capture=os.getenv("LIVE_AUTO_CAPTURE", "1").strip().lower()
            not in ("0", "false", "no"),
            live_confirm_frames=int(_env_float("LIVE_CONFIRM_FRAMES", 3)),
            default_gps=os.getenv("DEFAULT_GPS", "0.000000,0.000000"),
            supabase_url=os.getenv("SUPABASE_URL") or None,
            supabase_key=os.getenv("SUPABASE_KEY") or None,
        )


settings = Settings.from_env()
