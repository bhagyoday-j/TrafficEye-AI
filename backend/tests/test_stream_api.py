"""Tests for the live detection WebSocket.

These exercise the socket's contract - who may connect, and what a control
message answers - rather than the model output, so they run without weights.
The frame path is covered separately in ``test_streaming`` against a stubbed
session.
"""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from fastapi.testclient import TestClient  # noqa: E402
from starlette.websockets import WebSocketDisconnect  # noqa: E402

from api.auth import create_token  # noqa: E402
from api.stream import CLOSE_BUSY, CLOSE_FORBIDDEN, CLOSE_UNAUTHORIZED  # noqa: E402
from main import app  # noqa: E402

STREAM_PATH = "/api/v1/stream/detect"


def token_for(role: str) -> str:
    token, _ = create_token("someone@example.in", role)
    return token


class StreamHandshakeTests(unittest.TestCase):
    def setUp(self) -> None:
        self.client = TestClient(app)

    def test_missing_token_is_refused(self) -> None:
        with self.assertRaises(WebSocketDisconnect) as caught:
            with self.client.websocket_connect(STREAM_PATH):
                pass
        self.assertEqual(caught.exception.code, CLOSE_UNAUTHORIZED)

    def test_tampered_token_is_refused(self) -> None:
        forged = token_for("traffic_officer")[:-4] + "AAAA"
        with self.assertRaises(WebSocketDisconnect) as caught:
            with self.client.websocket_connect(f"{STREAM_PATH}?token={forged}"):
                pass
        self.assertEqual(caught.exception.code, CLOSE_UNAUTHORIZED)

    def test_unknown_role_is_refused(self) -> None:
        """Inference is the scarcest resource, so an unknown role gets no socket."""
        with self.assertRaises(WebSocketDisconnect) as caught:
            with self.client.websocket_connect(f"{STREAM_PATH}?token={token_for('citizen')}"):
                pass
        self.assertEqual(caught.exception.code, CLOSE_FORBIDDEN)

    def test_officer_gets_a_ready_handshake(self) -> None:
        with self.client.websocket_connect(f"{STREAM_PATH}?token={token_for('traffic_officer')}") as socket:
            ready = socket.receive_json()
        self.assertEqual(ready["type"], "ready")
        self.assertEqual(ready["role"], "traffic_officer")
        self.assertEqual(len(ready["stages"]), 8)
        self.assertIsInstance(ready["max_frame_bytes"], int)
        self.assertNotEqual(ready["helmet_refresh_frames"], 0)
        # The page states whether a violation is stored by itself or only on a
        # click, so both have to be on the handshake.
        self.assertIsInstance(ready["auto_capture"], bool)
        self.assertGreaterEqual(ready["confirm_frames"], 1)

    def test_analyst_may_watch_a_stream(self) -> None:
        with self.client.websocket_connect(f"{STREAM_PATH}?token={token_for('analyst')}") as socket:
            self.assertEqual(socket.receive_json()["type"], "ready")

    def test_concurrent_stream_limit_closes_extra_sockets(self) -> None:
        """Past the limit a client is told 'busy', not left waiting forever."""
        from api import stream as stream_module

        sockets = []
        try:
            for _ in range(stream_module.MAX_CONCURRENT_STREAMS):
                session = self.client.websocket_connect(f"{STREAM_PATH}?token={token_for('traffic_officer')}")
                session.__enter__()
                self.assertEqual(session.receive_json()["type"], "ready")
                sockets.append(session)

            with self.assertRaises(WebSocketDisconnect) as caught:
                with self.client.websocket_connect(f"{STREAM_PATH}?token={token_for('traffic_officer')}"):
                    pass
            self.assertEqual(caught.exception.code, CLOSE_BUSY)
        finally:
            for session in sockets:
                try:
                    session.__exit__(None, None, None)
                except Exception:  # noqa: BLE001 - already closed is fine
                    pass

    def test_a_slot_is_freed_when_a_stream_ends(self) -> None:
        """Regression: a leaked slot would eventually refuse every new stream."""
        from api import stream as stream_module

        for _ in range(stream_module.MAX_CONCURRENT_STREAMS + 2):
            with self.client.websocket_connect(f"{STREAM_PATH}?token={token_for('traffic_officer')}") as socket:
                self.assertEqual(socket.receive_json()["type"], "ready")
        self.assertEqual(stream_module._active_streams, 0)

    def test_busy_close_leaves_no_slot_held(self) -> None:
        """A refused connection must not consume the slot it failed to take."""
        from api import stream as stream_module

        sockets = []
        try:
            for _ in range(stream_module.MAX_CONCURRENT_STREAMS):
                session = self.client.websocket_connect(f"{STREAM_PATH}?token={token_for('traffic_officer')}")
                session.__enter__()
                session.receive_json()
                sockets.append(session)
            for _ in range(3):
                with self.assertRaises(WebSocketDisconnect):
                    with self.client.websocket_connect(f"{STREAM_PATH}?token={token_for('traffic_officer')}"):
                        pass
        finally:
            for session in sockets:
                try:
                    session.__exit__(None, None, None)
                except Exception:  # noqa: BLE001
                    pass
        self.assertEqual(stream_module._active_streams, 0)


class StreamControlMessageTests(unittest.TestCase):
    def setUp(self) -> None:
        self.client = TestClient(app)
        self.url = f"{STREAM_PATH}?token={token_for('super_admin')}&gps=19.78,74.47"

    def _connect(self):
        socket = self.client.websocket_connect(self.url)
        socket.__enter__()
        self.addCleanup(lambda: self._safe_exit(socket))
        ready = socket.receive_json()
        self.assertEqual(ready["type"], "ready")
        return socket

    @staticmethod
    def _safe_exit(socket) -> None:
        try:
            socket.__exit__(None, None, None)
        except Exception:  # noqa: BLE001 - the socket may already be closed
            pass

    def test_ping_is_answered(self) -> None:
        socket = self._connect()
        socket.send_json({"type": "ping"})
        self.assertEqual(socket.receive_json()["type"], "pong")

    def test_unknown_command_is_reported(self) -> None:
        socket = self._connect()
        socket.send_json({"type": "launch_missiles"})
        message = socket.receive_json()
        self.assertEqual(message["type"], "error")
        self.assertIn("launch_missiles", message["message"])

    def test_non_json_control_message_is_reported(self) -> None:
        socket = self._connect()
        socket.send_text("not json at all")
        message = socket.receive_json()
        self.assertEqual(message["type"], "error")
        self.assertIn("JSON", message["message"])

    def test_reset_acknowledges_with_fresh_stats(self) -> None:
        socket = self._connect()
        socket.send_json({"type": "reset"})
        message = socket.receive_json()
        self.assertEqual(message["type"], "reset")
        self.assertEqual(message["stats"]["frames"], 0)

    def test_garbage_frame_bytes_are_reported_not_fatal(self) -> None:
        """A partial or corrupt frame must not tear down the stream."""
        socket = self._connect()
        socket.send_bytes(b"\x00\x01 not an image")
        message = socket.receive_json()
        self.assertEqual(message["type"], "error")
        self.assertIn("decoded", message["message"])
        # Still usable afterwards.
        socket.send_json({"type": "ping"})
        self.assertEqual(socket.receive_json()["type"], "pong")

    def test_oversized_frame_is_dropped(self) -> None:
        from services.streaming import MAX_FRAME_BYTES

        socket = self._connect()
        with self.assertLogs("services.streaming", level="WARNING"):
            socket.send_bytes(b"\xff" * (MAX_FRAME_BYTES + 1))
            self.assertEqual(socket.receive_json()["type"], "error")

    def test_capture_requires_a_numeric_track_id(self) -> None:
        socket = self._connect()
        socket.send_json({"type": "capture", "track_id": "the bike"})
        message = socket.receive_json()
        self.assertEqual(message["type"], "error")
        self.assertIn("track_id", message["message"])

    def test_capture_of_an_untracked_vehicle_is_reported(self) -> None:
        """No frame has been seen yet, so there is nothing honest to capture."""
        socket = self._connect()
        socket.send_json({"type": "capture", "track_id": 3})
        message = socket.receive_json()
        self.assertEqual(message["type"], "error")
        self.assertEqual(message["track_id"], 3)


if __name__ == "__main__":
    unittest.main()
