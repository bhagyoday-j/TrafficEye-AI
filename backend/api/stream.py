"""Live detection over a WebSocket.

The dashboard captures frames from the browser camera and pushes them here; this
endpoint answers with the boxes and rule verdicts to draw. A separate REST call
would cost a TCP+TLS handshake per frame, which is why the stream is a socket.

Protocol
--------
Client -> server
    * binary  : one JPEG/PNG frame
    * ``{"type": "capture", "track_id": 3, "gps": "19.78,74.47"}``
    * ``{"type": "reset"}``
    * ``{"type": "ping"}``

Server -> client
    * ``{"type": "ready", ...}``                      once, on connect
    * ``{"type": "detections", "frame": n, ...}``      per frame
    * ``{"type": "case", "record": {...}}``            after a capture
    * ``{"type": "pong"}`` / ``{"type": "error", ...}``

Inference is CPU-bound and the loaded model is shared, so every frame is run in a
worker thread while holding the pipeline lock: the event loop keeps serving other
clients, and two streams cannot drive one model at the same time.
"""
from __future__ import annotations

import asyncio
import json
import logging
import threading
from typing import Any, Callable, TypeVar

from fastapi import APIRouter, HTTPException, Query, WebSocket, WebSocketDisconnect

from api.auth import decode_token
from services.pipeline import TrafficViolationPipeline, get_pipeline
from services.streaming import LIVE_ROLES, MAX_FRAME_BYTES, StreamSession, decode_frame

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api/v1", tags=["live"])

#: Concurrent live streams. Each one saturates a core while a frame is in flight,
#: so a laptop demo gets a useful number and anything beyond it is refused with a
#: clear signal rather than silently making every stream slow.
MAX_CONCURRENT_STREAMS = 4

#: Log a progress line every this many frames. A live loop is silent by design -
#: without this, "the camera sent nothing", "the frames failed to decode" and "no
#: vehicle was in shot" are indistinguishable from the server side.
LOG_EVERY_FRAMES = 20

#: WebSocket close codes (4000-4999 is the application range).
CLOSE_UNAUTHORIZED = 4401
CLOSE_FORBIDDEN = 4403
CLOSE_BUSY = 4429

# A plain counter rather than an ``asyncio.Semaphore``: the limit is a property of
# the process, not of one event loop, and binding it to a loop would break as soon
# as a second loop (a reload, a test client) opened a stream.
_active_streams = 0
_active_lock = threading.Lock()


def _try_acquire_stream() -> bool:
    """Reserve a stream slot, or ``False`` when the limit is already reached."""
    global _active_streams
    with _active_lock:
        if _active_streams >= MAX_CONCURRENT_STREAMS:
            return False
        _active_streams += 1
        return True


def _release_stream() -> None:
    global _active_streams
    with _active_lock:
        _active_streams = max(0, _active_streams - 1)

T = TypeVar("T")


def _infer(pipeline: TrafficViolationPipeline, call: Callable[..., T], *args: Any) -> T:
    """Run blocking inference under the shared pipeline lock."""
    with pipeline.lock():
        return call(*args)


async def _send(websocket: WebSocket, payload: dict[str, Any]) -> None:
    """Send JSON, ignoring a client that vanished mid-frame."""
    try:
        await websocket.send_json(payload)
    except (WebSocketDisconnect, RuntimeError):
        # The socket closed between the frame arriving and the result being
        # ready, which is the normal way a stream ends.
        raise WebSocketDisconnect()


@router.websocket("/stream/detect")
async def stream_detect(
    websocket: WebSocket,
    token: str = Query("", description="Bearer token issued by /api/v1/auth/login"),
    gps: str = Query("", description="Default GPS applied to captured cases"),
) -> None:
    """Stream camera frames in, get live detections out."""
    # Authenticate before accepting: an open socket here costs real CPU.
    try:
        principal = decode_token(token)
    except HTTPException:
        await websocket.close(code=CLOSE_UNAUTHORIZED)
        return
    if principal.get("role") not in LIVE_ROLES:
        await websocket.close(code=CLOSE_FORBIDDEN)
        return

    # Refuse rather than queue: a client told "busy" can retry or lower its frame
    # rate, whereas one silently waiting behind three other streams looks hung.
    if not _try_acquire_stream():
        await websocket.close(code=CLOSE_BUSY)
        return

    # Bound before the ``try`` so the handlers below can always report progress,
    # even if the socket drops during the handshake.
    frames_received = 0
    frame_errors = 0
    session: StreamSession | None = None

    try:
        await websocket.accept()
        pipeline = get_pipeline()
        session = StreamSession(pipeline=pipeline)
        current_gps = gps or None
        logger.info(
            "live stream opened: role=%s gps=%s client=%s",
            principal.get("role"),
            current_gps or "(unset)",
            getattr(websocket.client, "host", "?"),
        )

        await _send(
            websocket,
            {
                "type": "ready",
                "max_frame_bytes": MAX_FRAME_BYTES,
                "helmet_refresh_frames": session.helmet_refresh_frames,
                # The page states whether a violation will be stored by itself or
                # only when the operator clicks the vehicle.
                "auto_capture": session.auto_capture,
                "confirm_frames": session.confirm_frames,
                "stages": [stage["stage"] for stage in TrafficViolationPipeline.describe()],
                "role": principal.get("role"),
                # Sent up front so the page can warn that a capture will come back
                # rejected for a reason no overlay could show.
                "ocr": pipeline.ocr.availability(),
            },
        )

        while True:
            message = await websocket.receive()
            if message.get("type") == "websocket.disconnect":
                break

            data = message.get("bytes")
            if data is not None:
                frames_received += 1
                frame = decode_frame(data)
                if frame is None:
                    frame_errors += 1
                    if frame_errors <= 3 or frame_errors % LOG_EVERY_FRAMES == 0:
                        logger.warning(
                            "live stream: %d of %d frames could not be decoded (%d bytes)",
                            frame_errors,
                            frames_received,
                            len(data),
                        )
                    await _send(websocket, {"type": "error", "message": "frame could not be decoded"})
                    continue
                try:
                    detections = await asyncio.to_thread(_infer, pipeline, session.process, frame)
                except Exception:
                    # One bad frame must not end a live session: report it and
                    # keep reading, so the operator sees the problem in the UI
                    # instead of a dropped connection.
                    logger.exception("live detection failed for a single frame")
                    await _send(websocket, {"type": "error", "message": "detection failed for this frame"})
                    continue

                if frames_received == 1 or frames_received % LOG_EVERY_FRAMES == 0:
                    logger.info(
                        "live stream: frame %d %dx%d, %d vehicle(s), %d violation(s) on this frame",
                        frames_received,
                        frame.shape[1],
                        frame.shape[0],
                        len(detections),
                        sum(1 for d in detections if d.violation),
                    )

                await _send(
                    websocket,
                    {
                        "type": "detections",
                        "frame": session.frame_index,
                        "detections": [detection.to_dict() for detection in detections],
                        "stats": session.stats.to_dict(),
                    },
                )
                await _auto_capture(websocket, pipeline, session, current_gps)
                continue

            text = message.get("text")
            if not text:
                continue

            try:
                command = json.loads(text)
            except json.JSONDecodeError:
                await _send(websocket, {"type": "error", "message": "control message must be JSON"})
                continue

            kind = str(command.get("type", ""))
            if kind == "capture":
                await _handle_capture(websocket, pipeline, session, command, current_gps)
            elif kind == "reset":
                session.reset()
                current_gps = str(command.get("gps") or gps or "") or None
                await _send(websocket, {"type": "reset", "stats": session.stats.to_dict()})
            elif kind == "ping":
                await _send(websocket, {"type": "pong"})
            else:
                await _send(websocket, {"type": "error", "message": f"unknown command '{kind}'"})

    except WebSocketDisconnect:
        pass
    except Exception:  # pragma: no cover - defensive: never leak a 500 to the socket
        logger.exception("live stream failed")
        try:
            await _send(websocket, {"type": "error", "message": "the detection stream failed"})
        except WebSocketDisconnect:
            pass
    finally:
        # Logged here rather than in an ``except``: a client that closes cleanly
        # ends the loop with a disconnect *message* rather than an exception, and
        # that summary is the line an operator needs before restarting a stream.
        if session is not None and frames_received:
            logger.info(
                "live stream closed after %d frame(s) (%d undecodable): %d vehicle detection(s), %d violation(s)",
                frames_received,
                frame_errors,
                session.stats.vehicles_seen,
                session.stats.violations_seen,
            )
        elif frames_received or frame_errors:
            logger.info("live stream closed after %d frame(s), %d undecodable", frames_received, frame_errors)
        _release_stream()


async def _auto_capture(
    websocket: WebSocket,
    pipeline: TrafficViolationPipeline,
    session: StreamSession,
    default_gps: str | None,
) -> None:
    """Store a challan for every track whose violation has just been confirmed.

    Runs after the overlay payload for the frame, and announces itself first:
    a case costs seconds of plate detection and OCR against the ~0.1s frame
    budget, so the pause is real and the page should be able to say why.
    """
    for track_id, violation in session.take_pending_captures():
        await _send(websocket, {"type": "capturing", "track_id": track_id, "violation": violation})
        await _capture_track(websocket, pipeline, session, track_id, default_gps, manual=False)


async def _handle_capture(
    websocket: WebSocket,
    pipeline: TrafficViolationPipeline,
    session: StreamSession,
    command: dict[str, Any],
    default_gps: str | None,
) -> None:
    """Build a full case for one tracked vehicle the user selected."""
    try:
        track_id = int(command.get("track_id"))
    except (TypeError, ValueError):
        await _send(websocket, {"type": "error", "message": "capture requires a numeric track_id"})
        return

    gps = str(command.get("gps") or default_gps or "") or None
    await _capture_track(websocket, pipeline, session, track_id, gps, manual=True)


async def _capture_track(
    websocket: WebSocket,
    pipeline: TrafficViolationPipeline,
    session: StreamSession,
    track_id: int,
    gps: str | None,
    manual: bool,
) -> None:
    """Build, store and report one case. Shared by the click and automatic paths."""
    try:
        record = await asyncio.to_thread(_infer, pipeline, session.capture, track_id, gps)
    except Exception:
        logger.exception("capture failed for track %s", track_id)
        await _send(websocket, {"type": "error", "message": "could not build the case for this vehicle", "track_id": track_id})
        return

    if record is None:
        # Honest answer for an unknown track or a compliant rider: report it
        # rather than fabricating a case so the UI looks successful. An automatic
        # attempt is only logged - nobody asked for it, so a popup would be noise.
        if manual:
            await _send(
                websocket,
                {
                    "type": "error",
                    "message": "nothing to capture: the vehicle is no longer tracked or is not in violation",
                    "track_id": track_id,
                },
            )
        else:
            logger.info("auto capture skipped track %s: no longer in violation", track_id)
        return

    logger.info(
        "live stream: stored %s for track %s (%s), plate=%r status=%s",
        record.get("case_id"),
        track_id,
        "automatic" if not manual else "on request",
        record.get("plate"),
        record.get("status"),
    )
    await _send(
        websocket,
        {
            "type": "case",
            "track_id": track_id,
            "record": record,
            "automatic": not manual,
            "stats": session.stats.to_dict(),
        },
    )
