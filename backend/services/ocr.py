"""Stage 6 - OCR on the cropped plate image.

Input contract
    only the plate image, e.g. ``MH17AB1234.jpg``

Output contract
    ``{"text": "MH17AB1234", "confidence": 0.95}``

EasyOCR and PaddleOCR are both supported; whichever is installed is used.
Neither is a hard dependency: if no OCR engine is available the stage reports
``engine="unavailable"`` and the verification engine rejects the case instead of
crashing the pipeline.  Raw text is normalised into a canonical Indian plate
format (``SSDDLLDDDD``) before it is used as evidence.
"""
from __future__ import annotations

import logging
import re
from typing import Any, Callable

import cv2
import numpy as np

from config import Settings, settings as default_settings
from services.contracts import OCRResult

logger = logging.getLogger(__name__)

#: Canonical Indian registration: 2 state letters, 1-2 RTO digits,
#: 1-3 series letters, 4 digits (e.g. MH17AB1234).
PLATE_PATTERN = re.compile(r"^[A-Z]{2}[0-9]{1,2}[A-Z]{1,3}[0-9]{4}$")
NON_ALNUM = re.compile(r"[^A-Z0-9]")

#: Characters OCR commonly confuses, keyed by the character that was read.
DIGIT_FIXES = {"O": "0", "Q": "0", "D": "0", "I": "1", "L": "1", "Z": "2", "S": "5", "B": "8", "G": "6", "T": "7"}
LETTER_FIXES = {"0": "O", "1": "I", "2": "Z", "5": "S", "8": "B", "6": "G", "7": "T", "4": "A"}


def clean_text(text: str) -> str:
    """Uppercase and strip everything that is not ``A-Z``/``0-9``."""
    return NON_ALNUM.sub("", (text or "").upper())


def _layout_candidates(text: str) -> list[str]:
    """Repair confusable characters for every plausible plate layout.

    A plate is ``SS + RTO(1-2 digits) + series(1-3 letters) + 4 digits``; the RTO
    and series lengths are variable, so each split is repaired independently and
    the caller keeps the first candidate that matches the canonical format.
    """
    candidates: list[str] = []
    limit = len(text)
    for rto_digits in (1, 2):
        for series_letters in (1, 2, 3):
            if 2 + rto_digits + series_letters + 4 != limit:
                continue
            letter_pos = set(range(2)) | set(range(2 + rto_digits, 2 + rto_digits + series_letters))
            digit_pos = set(range(2, 2 + rto_digits)) | set(range(limit - 4, limit))
            chars = list(text)
            for i, ch in enumerate(chars):
                if i in letter_pos and ch in LETTER_FIXES:
                    chars[i] = LETTER_FIXES[ch]
                elif i in digit_pos and ch in DIGIT_FIXES:
                    chars[i] = DIGIT_FIXES[ch]
            candidates.append("".join(chars))
    return candidates


def normalize_plate(text: str, min_chars: int = 6) -> tuple[str, bool]:
    """Return ``(normalized_text, is_valid)`` for a raw OCR string."""
    cleaned = clean_text(text)
    if len(cleaned) < min_chars:
        return cleaned, False

    # ``(raw_reference, repaired_candidate)`` pairs; the raw reference is used to
    # score how much repair each candidate needed.
    variants: list[tuple[str, str]] = [(cleaned, cleaned)]
    variants.extend((cleaned, candidate) for candidate in _layout_candidates(cleaned))
    # A longer read may contain a stray leading/trailing character.
    if len(cleaned) == 11:
        trimmed = cleaned[1:]
        variants.extend((trimmed, candidate) for candidate in _layout_candidates(trimmed))

    # Several layouts are legal for the same string (e.g. MH17AB1234 vs
    # MH1TAB1234).  Prefer the reading that needed the fewest character repairs.
    best: tuple[int, str] | None = None
    for base, candidate in variants:
        if not PLATE_PATTERN.match(candidate):
            continue
        edits = sum(1 for a, b in zip(base, candidate) if a != b)
        if best is None or edits < best[0]:
            best = (edits, candidate)
    if best is not None:
        return best[1], True

    for _, candidate in variants:
        if len(candidate) == 10:
            return candidate, False
    return (variants[-1][1] if variants else cleaned), False


#: PaddleOCR's own detector resizes its input *down* to a limit and never
#: enlarges it, so a plate that arrives 50 px wide is recognised at 50 px. Number
#: plates are the smallest object this pipeline reads - a rider filling a third of
#: a 720p frame still leaves the plate around 50x20 px - so crops are enlarged
#: before recognition. Bounded, because past a point it adds cost, not detail.
OCR_MAX_ZOOM = 6.0


def upscale_for_ocr(image: np.ndarray, min_side: int, max_zoom: float = OCR_MAX_ZOOM) -> np.ndarray:
    """Enlarge ``image`` so its longest side is at least ``min_side`` pixels.

    Returns the image unchanged when it is already large enough or when
    ``min_side`` is disabled, so this can be applied unconditionally.
    """
    if image is None or getattr(image, "size", 0) == 0 or min_side <= 0:
        return image
    height, width = image.shape[:2]
    longest = max(height, width)
    if longest <= 0 or longest >= min_side:
        return image
    factor = min(min_side / float(longest), max_zoom)
    if factor <= 1.0:
        return image
    return cv2.resize(
        image,
        (max(1, int(round(width * factor))), max(1, int(round(height * factor)))),
        interpolation=cv2.INTER_CUBIC,
    )


#: PaddlePaddle 3.x runs its oneDNN path for these models through the new PIR
#: executor, which raises ``ConvertPirAttribute2RuntimeAttribute not support
#: [pir::ArrayAttribute<pir::DoubleAttribute>]`` on every ``predict`` call.
#: The engine still *constructs* with oneDNN enabled - only inference dies - so
#: this cannot be left to the caller to discover.  Plate crops are tiny, so the
#: lost oneDNN acceleration is irrelevant next to reading nothing at all.
PADDLE_DISABLE_MKLDNN = True


def build_paddleocr(langs: list[str] | None = None) -> Any:
    """Construct a PaddleOCR reader across the 2.x and 3.x APIs.

    PaddleOCR 3.x renamed ``use_angle_cls`` to ``use_textline_orientation`` and
    dropped ``show_log``, so every plausible argument set is tried in turn and
    the real errors are reported together if all of them fail.

    ``enable_mkldnn`` is only passed when it is known to be accepted; a build
    that rejects it is tried last, unsuppressed, so the flag itself can never be
    the reason nothing works.
    """
    from paddleocr import PaddleOCR

    lang = (langs or ["en"])[0]
    anti_mkldnn = {"enable_mkldnn": False} if PADDLE_DISABLE_MKLDNN else {}
    attempts: list[dict] = [
        {"lang": lang, "use_textline_orientation": True, **anti_mkldnn},
        {"lang": lang, "use_angle_cls": True, **anti_mkldnn},
        {"lang": lang, **anti_mkldnn},
        # Last resort: an older/newer build with a different signature, or one
        # whose oneDNN path is not affected.
        {"lang": lang},
    ]
    errors: list[str] = []
    for kwargs in attempts:
        try:
            return PaddleOCR(**kwargs)
        except Exception as exc:
            errors.append(f"{sorted(kwargs)} -> {type(exc).__name__}: {exc}")
    raise RuntimeError("Could not construct PaddleOCR. Tried: " + " | ".join(errors))


class PlateOCR:
    """Plate-text reader backed by EasyOCR or PaddleOCR."""

    def __init__(self, engine: str | None = None, cfg: Settings | None = None, langs: list[str] | None = None) -> None:
        self.cfg = cfg or default_settings
        self.requested_engine = (engine or self.cfg.ocr_engine or "auto").lower()
        self.langs = langs or ["en"]
        self._reader: Any = None
        self._reader_engine: str | None = None

    # -- engine selection --------------------------------------------------
    @property
    def engine_name(self) -> str:
        if self._reader_engine:
            return self._reader_engine
        return self._detect_engine()[0]

    def availability(self) -> dict[str, Any]:
        """Whether the selected engine can actually run, without building it.

        ``engine_name`` is not a health signal on its own: ``paddleocr`` imports
        cleanly while PaddleX refuses to construct its OCR pipeline because a
        *metadata-only* dependency is absent, so the failure only surfaces much
        later as "plate not recognised" on every case. This resolves the same gate
        PaddleX applies, which is cheap - unlike constructing the engine, which
        downloads models.
        """
        engine = self.engine_name
        if engine == "unavailable":
            return {
                "engine": "unavailable",
                "available": False,
                "hint": (
                    "No OCR engine is installed, so no plate can be read and every case "
                    "will be rejected. Install one with `python scripts/install_ocr.py`, "
                    "or install easyocr and set OCR_ENGINE=easyocr."
                ),
            }

        if engine == "paddleocr":
            blocker = self._paddlex_blocker()
            if blocker:
                return {
                    "engine": engine,
                    "available": False,
                    "hint": (
                        f"PaddleOCR cannot start: missing {blocker}. PaddleX refuses to build "
                        "its OCR pipeline without them, so every plate is unreadable. Run "
                        "`python scripts/install_ocr.py` to see the details."
                    ),
                }

        return {"engine": engine, "available": True, "hint": ""}

    @staticmethod
    def _paddlex_blocker() -> str:
        """The PaddleX dependencies whose absence stops the OCR pipeline.

        PaddleX enables a pipeline only when *every* dependency of one of its
        extras is importable, and it resolves those by distribution metadata. The
        classic trap is ``opencv-contrib-python``: ``opencv-python`` provides the
        same ``cv2`` module, but PaddleX looks the distribution up by name, finds
        nothing, and refuses to start.
        """
        try:  # pragma: no cover - depends on the installed PaddleX layout
            from paddlex.utils.deps import EXTRAS, is_dep_available, is_extra_available
        except Exception:  # noqa: BLE001 - PaddleX is an optional dependency
            return ""

        try:
            if is_extra_available("ocr") or is_extra_available("ocr-core"):
                return ""
            missing: list[str] = []
            for extra in ("ocr", "ocr-core"):
                for dep in EXTRAS.get(extra, []):
                    if not is_dep_available(dep) and dep not in missing:
                        missing.append(dep)
            return ", ".join(missing) or "an unlisted PaddleX dependency"
        except Exception:  # noqa: BLE001
            return ""

    def _detect_engine(self) -> tuple[str, Callable[[], Any] | None]:
        """Pick an engine without importing both heavy back-ends."""
        if self.requested_engine in ("none", "off", "disabled"):
            return "unavailable", None

        order = ["easyocr", "paddleocr"] if self.requested_engine == "auto" else [self.requested_engine]
        for name in order:
            available = self._is_importable(name)
            if available:
                return name, (lambda name=name: self._load(name))
        return "unavailable", None

    @staticmethod
    def _is_importable(module: str) -> bool:
        import importlib.util

        try:
            return importlib.util.find_spec(module) is not None
        except (ImportError, ValueError):
            return False

    def _load(self, name: str) -> Any:
        if name == "easyocr":
            import easyocr

            return easyocr.Reader(self.langs, gpu=False)
        if name == "paddleocr":
            return build_paddleocr(self.langs)
        raise ValueError(f"Unsupported OCR engine '{name}'")

    def _ensure_reader(self) -> tuple[str, Any]:
        if self._reader is not None:
            return self._reader_engine or "unavailable", self._reader
        name, loader = self._detect_engine()
        if loader is None:
            return "unavailable", None
        self._reader = loader()
        self._reader_engine = name
        return name, self._reader

    # -- public API --------------------------------------------------------
    def read(self, plate_image: np.ndarray) -> OCRResult:
        """Read the registration number from a cropped plate image."""
        if plate_image is None or getattr(plate_image, "size", 0) == 0:
            return OCRResult(text="", confidence=0.0, engine="unavailable", raw_text="", valid_format=False)

        # Load and run inside the guard: a broken/missing engine must degrade to
        # "unavailable" and let the verification engine reject the case, rather
        # than raising out of the pipeline and failing the whole request.
        try:
            engine, reader = self._ensure_reader()
            if reader is None:
                return OCRResult(text="", confidence=0.0, engine="unavailable", raw_text="", valid_format=False)
            raw_text, confidence = self._run(reader, engine, upscale_for_ocr(plate_image, self.cfg.ocr_min_side))
        except Exception as exc:  # pragma: no cover - engine specific failures
            logger.warning("OCR engine failed (%s); reporting an unreadable plate", exc)
            return OCRResult(text="", confidence=0.0, engine="unavailable", raw_text="", valid_format=False)

        text, valid = normalize_plate(raw_text, min_chars=self.cfg.ocr_min_chars)
        return OCRResult(text=text, confidence=confidence, engine=engine, raw_text=raw_text, valid_format=valid)

    def _run(self, reader: Any, engine: str, image: np.ndarray) -> tuple[str, float]:
        if engine == "easyocr":
            results = reader.readtext(image)
            if not results:
                return "", 0.0
            best = max(results, key=lambda item: float(item[2]))
            return str(best[1]), float(best[2])

        if engine == "paddleocr":
            results = self._paddle_call(reader, image)
            texts: list[tuple[str, float]] = []
            for page in results or []:
                texts.extend(_paddle_texts(page))
            if not texts:
                return "", 0.0
            best_text, best_conf = max(texts, key=lambda item: item[1])
            return best_text, best_conf

        raise ValueError(f"Unsupported OCR engine '{engine}'")

    @staticmethod
    def _paddle_call(reader: Any, image: np.ndarray) -> Any:
        """Call whichever entry point this PaddleOCR version exposes."""
        predict = getattr(reader, "predict", None)
        if callable(predict):
            try:
                return predict(image)
            except Exception:  # fall through to the legacy API
                pass
        try:
            return reader.ocr(image, cls=True)
        except TypeError:
            return reader.ocr(image)


def _paddle_texts(page: Any) -> list[tuple[str, float]]:
    """Normalise one PaddleOCR page into ``(text, confidence)`` pairs.

    PaddleOCR 3.x returns mapping-like results (``rec_texts`` / ``rec_scores``);
    2.x returns ``[[box, (text, score)], ...]``.
    """
    texts: list[tuple[str, float]] = []

    getter = getattr(page, "get", None)
    if callable(getter):
        rec_texts = getter("rec_texts") or []
        rec_scores = getter("rec_scores") or []
        for index, text in enumerate(rec_texts):
            try:
                score = float(rec_scores[index])
            except (IndexError, TypeError, ValueError):
                score = 0.5
            texts.append((str(text), score))
        return texts

    for line in page or []:
        if isinstance(line, (list, tuple)) and len(line) >= 2:
            payload = line[1]
            if isinstance(payload, (list, tuple)) and payload:
                try:
                    score = float(payload[1]) if len(payload) > 1 else 0.5
                except (TypeError, ValueError):
                    score = 0.5
                texts.append((str(payload[0]), score))
    return texts
