"""FastAPI entry point.

Run from the ``backend`` directory::

    uvicorn main:app --reload
"""
from __future__ import annotations

import logging
import os

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from api.auth import router as auth_router
from api.routes import router
from api.stream import router as stream_router
from config import BASE_DIR, EVIDENCE_DIR
from services.pipeline import TrafficViolationPipeline

STATIC_DIR = BASE_DIR / "static"
INDEX_FILE = STATIC_DIR / "index.html"

#: Third-party loggers that are chatty at INFO and say nothing about this app.
NOISY_LOGGERS = ("matplotlib", "PIL", "urllib3", "paddle", "paddlex", "httpx", "asyncio")


def configure_logging() -> None:
    """Make application log records visible.

    Uvicorn configures only its own loggers (``uvicorn``, ``uvicorn.error``,
    ``uvicorn.access``) and leaves the root logger at ``WARNING`` with no handler.
    Every ``logger.info`` in this codebase was therefore dropped, which made a
    live stream that received no frames indistinguishable from one that received
    frames and simply found no vehicle - the exact question an operator asks.

    ``LOG_LEVEL`` sets the threshold; the default is ``INFO``.
    """
    level = getattr(logging, os.getenv("LOG_LEVEL", "INFO").upper(), logging.INFO)
    root = logging.getLogger()
    if not any(isinstance(handler, logging.StreamHandler) for handler in root.handlers):
        handler = logging.StreamHandler()
        handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)-7s %(name)s: %(message)s", "%H:%M:%S"))
        root.addHandler(handler)
    root.setLevel(level)
    for name in NOISY_LOGGERS:
        logging.getLogger(name).setLevel(max(level, logging.WARNING))


configure_logging()


class NoStoreStaticFiles(StaticFiles):
    """Serve evidence images with caching switched off.

    Case ids are reused across resets, so ``/evidence/CASE001/proof.jpg`` can
    legitimately point at a different photo later. A cached copy would show a
    reviewer an image from a previous run under a current case's URL.
    """

    def file_response(self, *args, **kwargs):
        response = super().file_response(*args, **kwargs)
        response.headers["Cache-Control"] = "no-store, must-revalidate"
        return response

app = FastAPI(
    title="TrafficEye AI - Mobile is Traffic Police",
    version="0.1.0",
    description=(
        "Traffic violation detection pipeline: YOLO11 vehicle detection, ByteTrack "
        "tracking, helmet + plate detection, OCR, evidence generation and verification."
    ),
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(auth_router)
app.include_router(router)
app.include_router(stream_router)

# Proof images written by the evidence generator are exposed read-only so the
# test console (and any future review UI) can render them.
app.mount("/evidence", NoStoreStaticFiles(directory=str(EVIDENCE_DIR)), name="evidence")


@app.get("/health", tags=["ops"])
def health() -> dict:
    return {"status": "ok", "stages": len(TrafficViolationPipeline.describe())}


@app.get("/", include_in_schema=False)
def console() -> FileResponse:
    """Serve the plain-HTML test console for the AI service."""
    if not INDEX_FILE.exists():
        raise HTTPException(status_code=404, detail="Test console not found (backend/static/index.html is missing)")
    return FileResponse(INDEX_FILE, media_type="text/html")


if __name__ == "__main__":  # pragma: no cover
    import uvicorn

    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=False)
