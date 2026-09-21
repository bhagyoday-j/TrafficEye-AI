"""Tests for the live detection session.

The live path deliberately shares its rule engine, helmet stage and case builder
with the stored-evidence pipeline, so these tests stub only the two sources of
non-determinism - the tracker and the helmet model - and assert the behaviour a
browser overlay depends on: stable boxes, an honest violation verdict, and a
challan built from the frame the user was looking at.
"""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from services.contracts import BBox, HelmetResult, TrackedVehicle, ViolationEvent  # noqa: E402
from services.streaming import (  # noqa: E402
    MAX_FRAME_BYTES,
    LiveDetection,
    StreamSession,
    decode_frame,
)

BIKE_BBOX: BBox = (120, 80, 250, 300)
CAR_BBOX: BBox = (400, 100, 650, 350)


class StubTracker:
    """Returns a canned vehicle list, counting how often it was asked."""

    def __init__(self, vehicles: list[TrackedVehicle] | None = None) -> None:
        self.vehicles = vehicles if vehicles is not None else [
            TrackedVehicle(track_id=17, cls="motorcycle", confidence=0.9, bbox=BIKE_BBOX)
        ]
        self.calls = 0
        self.resets = 0

    def update(self, frame):  # noqa: ANN001
        self.calls += 1
        return list(self.vehicles)

    def reset(self) -> None:
        self.resets += 1


class StubHelmetDetector:
    """A helmet stage whose verdict can be changed mid-test."""

    def __init__(self, wearing: bool = False, confidence: float = 0.9) -> None:
        self.wearing = wearing
        self.confidence = confidence
        self.calls = 0

    def detect(self, frame, bbox, vehicle_cls="motorcycle"):  # noqa: ANN001
        self.calls += 1
        return HelmetResult(
            wearing=self.wearing,
            confidence=self.confidence,
            method="model",
            rider_count=1,
        )


class StubDetector:
    """Only ``resolve_imgsz`` is touched by the session."""

    @staticmethod
    def resolve_imgsz(frame):  # noqa: ANN001
        return 960


class StubRules:
    """Mirrors ``ViolationRuleEngine``'s contract with a single helmet rule."""

    def __init__(self) -> None:
        self.calls = 0

    def evaluate(self, vehicle: TrackedVehicle, helmet: HelmetResult) -> list[ViolationEvent]:
        self.calls += 1
        if vehicle.cls in ("motorcycle", "bicycle") and not helmet.wearing:
            return [
                ViolationEvent(
                    violation="NO_HELMET",
                    track_id=vehicle.track_id,
                    vehicle_type=vehicle.cls,
                    confidence=min(vehicle.confidence, helmet.confidence),
                    detail="stub",
                )
            ]
        return []


class StubPipeline:
    """The slice of ``TrafficViolationPipeline`` the session uses."""

    def __init__(self, detector=None, helmet=None, rules=None) -> None:
        self.cfg = None
        self.detector = detector or StubDetector()
        self.helmet_detector = helmet or StubHelmetDetector()
        self.rules = rules or StubRules()
        self.evaluate_calls = 0
        self.build_calls: list[int] = []

    def evaluate_vehicle(self, frame, vehicle):  # noqa: ANN001
        self.evaluate_calls += 1
        helmet = self.helmet_detector.detect(frame, vehicle.bbox, vehicle.cls)
        return helmet, self.rules.evaluate(vehicle, helmet)

    def build_case(self, frame, vehicle, helmet, violation, gps=None, timestamp=None):  # noqa: ANN001
        self.build_calls.append(int(vehicle.track_id))
        return {
            "case_id": f"CASE{len(self.build_calls):03d}",
            "status": "VERIFIED",
            "violation": violation.violation,
            "vehicle_type": vehicle.cls,
            "plate": "MH17AB1234",
            "gps": gps or "",
            "track_id": int(vehicle.track_id),
            "helmet": helmet.to_dict(),
        }


def make_frame(width: int = 640, height: int = 480) -> np.ndarray:
    return np.full((height, width, 3), 70, dtype=np.uint8)


def encode_jpeg(frame: np.ndarray) -> bytes:
    ok, buffer = cv2.imencode(".jpg", frame)
    assert ok
    return buffer.tobytes()


class DecodeFrameTests(unittest.TestCase):
    def test_decodes_a_real_jpeg(self) -> None:
        decoded = decode_frame(encode_jpeg(make_frame()))
        self.assertIsNotNone(decoded)
        assert decoded is not None
        self.assertEqual(decoded.shape[:2], (480, 640))

    def test_empty_and_garbage_are_rejected_without_raising(self) -> None:
        self.assertIsNone(decode_frame(b""))
        self.assertIsNone(decode_frame(b"this is not an image"))

    def test_truncated_frame_is_rejected(self) -> None:
        """A half-arrived frame is normal on a busy socket; skip it, don't crash."""
        payload = encode_jpeg(make_frame())
        self.assertIsNone(decode_frame(payload[: len(payload) // 3]))

    def test_oversized_frame_is_rejected_before_decoding(self) -> None:
        # The drop is logged, because a stream that silently discards every frame
        # is otherwise indistinguishable from a camera that sees nothing.
        with self.assertLogs("services.streaming", level="WARNING") as logs:
            self.assertIsNone(decode_frame(b"\xff" * (MAX_FRAME_BYTES + 1)))
        self.assertIn("oversized", " ".join(logs.output))


class StreamSessionTests(unittest.TestCase):
    def setUp(self) -> None:
        self.helmet = StubHelmetDetector(wearing=False)
        self.rules = StubRules()
        self.pipeline = StubPipeline(helmet=self.helmet, rules=self.rules)
        self.tracker = StubTracker()
        self.session = StreamSession(
            pipeline=self.pipeline,  # type: ignore[arg-type]
            tracker=self.tracker,  # type: ignore[arg-type]
            cfg=None,  # type: ignore[arg-type]
            helmet_refresh_frames=3,
        )
        self.frame = make_frame()

    def test_helmetless_rider_is_reported_on_the_first_frame(self) -> None:
        detections = self.session.process(self.frame)
        self.assertEqual(len(detections), 1)
        detection = detections[0]
        self.assertEqual(detection.track_id, 17)
        self.assertEqual(detection.vehicle_type, "motorcycle")
        self.assertEqual(detection.violation, "NO_HELMET")
        self.assertFalse(detection.helmet)
        self.assertEqual(detection.bbox, list(BIKE_BBOX))

    def test_compliant_rider_reports_no_violation(self) -> None:
        self.helmet.wearing = True
        detections = self.session.process(self.frame)
        self.assertIsNone(detections[0].violation)
        self.assertTrue(detections[0].helmet)

    def test_payload_is_json_ready(self) -> None:
        payload = self.session.process(self.frame)[0].to_dict()
        for key in ("track_id", "vehicle_type", "confidence", "bbox", "violation", "helmet", "riders"):
            self.assertIn(key, payload)
        self.assertIsInstance(payload["bbox"], list)
        self.assertIsInstance(payload["track_id"], int)

    def test_helmet_verdict_is_cached_between_refreshes(self) -> None:
        """The checkpoint dominates the frame budget, so it must not run per frame."""
        for _ in range(3):
            self.session.process(self.frame)
        self.assertEqual(self.helmet.calls, 1)
        self.assertEqual(self.session.stats.helmet_inferences, 1)
        # Past the refresh window it is recomputed, so a rider who puts a helmet
        # on mid-stream is eventually seen wearing one.
        self.session.process(self.frame)
        self.assertEqual(self.helmet.calls, 2)

    def test_rules_run_every_frame_even_when_the_helmet_verdict_is_cached(self) -> None:
        for _ in range(4):
            self.session.process(self.frame)
        self.assertEqual(self.rules.calls, 4)

    def test_refreshed_verdict_changes_the_reported_violation(self) -> None:
        self.assertEqual(self.session.process(self.frame)[0].violation, "NO_HELMET")
        self.helmet.wearing = True
        for _ in range(4):
            detections = self.session.process(self.frame)
        self.assertIsNone(detections[0].violation)

    def test_non_two_wheeler_skips_the_helmet_model(self) -> None:
        """A car cannot breach the helmet rule, so the model pass is pure cost."""
        self.tracker.vehicles = [TrackedVehicle(track_id=4, cls="car", confidence=0.95, bbox=CAR_BBOX)]
        detections = self.session.process(self.frame)
        self.assertEqual(self.helmet.calls, 0)
        self.assertIsNone(detections[0].violation)
        # ``None`` (not applicable) rather than ``True``, so the overlay cannot
        # render a "helmet ok" badge on a car.
        self.assertIsNone(detections[0].helmet)

    def test_empty_frame_is_ignored(self) -> None:
        self.assertEqual(self.session.process(np.zeros((0, 0, 3), dtype=np.uint8)), [])
        self.assertEqual(self.session.stats.frames, 0)

    def test_stats_explain_a_quiet_stream(self) -> None:
        self.helmet.wearing = True
        self.session.process(self.frame)
        stats = self.session.stats.to_dict()
        self.assertEqual(stats["frames"], 1)
        self.assertEqual(stats["vehicles_seen"], 1)
        self.assertEqual(stats["violations_seen"], 0)
        self.assertEqual(stats["imgsz"], 960)

    def test_imgsz_is_resolved_once_and_reported(self) -> None:
        self.session.process(self.frame)
        self.session.process(self.frame)
        self.assertEqual(self.session.stats.imgsz, 960)

    def test_reset_clears_tracks_and_counters(self) -> None:
        self.session.process(self.frame)
        self.session.reset()
        self.assertEqual(self.tracker.resets, 1)
        self.assertIsNone(self.session.last_frame)
        self.assertEqual(self.session.stats.frames, 0)
        self.assertEqual(self.session.frame_index, 0)
        # The helmet cache is gone, so the next frame re-runs the checkpoint.
        self.session.process(self.frame)
        self.assertEqual(self.helmet.calls, 2)

    def test_stale_tracks_are_pruned(self) -> None:
        """A vehicle that leaves the scene must not keep a capture slot forever."""
        self.session.process(self.frame)
        self.tracker.vehicles = []
        for _ in range(70):
            self.session.process(self.frame)
        self.assertIsNone(self.session.capture(17))
        self.assertEqual(self.session._seen, {})

    def test_frame_index_advances_per_processed_frame(self) -> None:
        self.session.process(self.frame)
        self.session.process(self.frame)
        self.assertEqual(self.session.frame_index, 2)


class StreamCaptureTests(unittest.TestCase):
    def setUp(self) -> None:
        self.helmet = StubHelmetDetector(wearing=False)
        self.pipeline = StubPipeline(helmet=self.helmet)
        self.session = StreamSession(
            pipeline=self.pipeline,  # type: ignore[arg-type]
            tracker=StubTracker(),  # type: ignore[arg-type]
            cfg=None,  # type: ignore[arg-type]
        )
        self.frame = make_frame()

    def test_capture_builds_a_case_for_a_track_in_violation(self) -> None:
        self.session.process(self.frame)
        record = self.session.capture(17, gps="19.78,74.47")
        self.assertIsNotNone(record)
        assert record is not None
        self.assertEqual(record["violation"], "NO_HELMET")
        self.assertEqual(record["gps"], "19.78,74.47")
        self.assertEqual(record["track_id"], 17)
        self.assertEqual(self.pipeline.build_calls, [17])
        self.assertEqual(self.session.stats.cases_captured, 1)

    def test_capture_before_any_frame_returns_none(self) -> None:
        self.assertIsNone(self.session.capture(17))
        self.assertEqual(self.pipeline.build_calls, [])

    def test_capture_of_an_unknown_track_returns_none(self) -> None:
        self.session.process(self.frame)
        self.assertIsNone(self.session.capture(999))
        self.assertEqual(self.pipeline.build_calls, [])

    def test_capture_of_a_compliant_vehicle_returns_none(self) -> None:
        """Clicking a rider who is wearing a helmet must not invent a challan."""
        self.session.process(self.frame)
        self.helmet.wearing = True
        self.assertIsNone(self.session.capture(17))
        self.assertEqual(self.pipeline.build_calls, [])
        self.assertEqual(self.session.stats.cases_captured, 0)

    def test_capture_recomputes_a_stale_helmet_verdict(self) -> None:
        """Regression: a cached verdict is up to N frames old.

        The cache exists to keep the overlay cheap. Relying on it for the challan
        would let a rider who put a helmet on - or took one off - mid-stream be
        judged on a verdict from seconds ago.
        """
        # Frame 1: cached as "no helmet" (a violation).
        self.session.process(self.frame)
        # The rider is now wearing one, but the cache still says otherwise for
        # the next few frames.
        self.helmet.wearing = True
        self.assertFalse(self.session._helmet[17][0].wearing)  # stale cache

        self.assertIsNone(self.session.capture(17))
        self.assertEqual(self.pipeline.build_calls, [])
        # The refreshed verdict was written back, so the overlay agrees.
        self.assertTrue(self.session._helmet[17][0].wearing)

    def test_capture_records_the_fresh_verdict_for_a_violation(self) -> None:
        self.session.process(self.frame)
        self.helmet.wearing = False
        self.helmet.confidence = 0.95
        record = self.session.capture(17)
        assert record is not None
        self.assertFalse(record["helmet"]["helmet"])
        self.assertAlmostEqual(record["helmet"]["confidence"], 0.95, places=4)

    def test_capture_uses_the_frame_the_user_saw(self) -> None:
        first = make_frame()
        first[:, :] = 10
        self.session.process(first)
        second = make_frame()
        second[:, :] = 200
        self.session.process(second)
        # The record must come from the most recent frame, not the first one.
        self.assertTrue(np.array_equal(self.session.last_frame, second))

    def test_each_capture_produces_its_own_case(self) -> None:
        self.session.process(self.frame)
        self.session.capture(17)
        self.session.capture(17)
        self.assertEqual(self.pipeline.build_calls, [17, 17])
        self.assertEqual(self.session.stats.cases_captured, 2)


class AutoCaptureTests(unittest.TestCase):
    """A confirmed violation is stored without a click (see ``_note_violation``)."""

    def setUp(self) -> None:
        self.frame = make_frame()

    def _session(self, *, wearing: bool = False, auto_capture: bool = True, confirm: int = 3) -> StreamSession:
        self.helmet = StubHelmetDetector(wearing=wearing)
        self.pipeline = StubPipeline(helmet=self.helmet)
        # ``helmet_refresh_frames=1`` so each frame re-runs the stub and the
        # consecutive-frame count can be driven exactly. The cache is otherwise
        # the point of the stream path and is covered above.
        return StreamSession(
            pipeline=self.pipeline,  # type: ignore[arg-type]
            tracker=StubTracker(),  # type: ignore[arg-type]
            cfg=None,  # type: ignore[arg-type]
            helmet_refresh_frames=1,
            auto_capture=auto_capture,
            confirm_frames=confirm,
        )

    def test_violation_is_queued_only_once_it_is_confirmed(self) -> None:
        session = self._session(confirm=3)
        session.process(self.frame)
        session.process(self.frame)
        self.assertEqual(session.take_pending_captures(), [])

        session.process(self.frame)
        self.assertEqual(session.take_pending_captures(), [(17, "NO_HELMET")])

        # Drained once, and never queued again for the same vehicle - otherwise
        # every third frame would store another challan for one rider.
        for _ in range(4):
            session.process(self.frame)
        self.assertEqual(session.take_pending_captures(), [])

    def test_a_gap_in_the_violation_restarts_the_count(self) -> None:
        """The count is of *consecutive* frames, so a flipped verdict resets it."""
        session = self._session(confirm=3)
        session.process(self.frame)
        session.process(self.frame)
        self.helmet.wearing = True  # helmet goes on for one frame
        session.process(self.frame)
        self.helmet.wearing = False
        session.process(self.frame)
        session.process(self.frame)
        self.assertEqual(session.take_pending_captures(), [])

        session.process(self.frame)
        self.assertEqual(session.take_pending_captures(), [(17, "NO_HELMET")])

    def test_compliant_riders_and_cars_are_never_queued(self) -> None:
        session = self._session(wearing=True)
        for _ in range(5):
            session.process(self.frame)
        self.assertEqual(session.take_pending_captures(), [])

        session = self._session()
        session.tracker.vehicles = [TrackedVehicle(track_id=4, cls="car", confidence=0.95, bbox=CAR_BBOX)]
        for _ in range(5):
            session.process(self.frame)
        self.assertEqual(session.take_pending_captures(), [])

    def test_auto_capture_can_be_switched_off(self) -> None:
        session = self._session(auto_capture=False)
        for _ in range(5):
            session.process(self.frame)
        self.assertEqual(session.take_pending_captures(), [])

    def test_a_manual_capture_suppresses_the_automatic_one(self) -> None:
        """One vehicle, one challan - however it was triggered."""
        session = self._session(confirm=3)
        session.process(self.frame)
        self.assertIsNotNone(session.capture(17))
        for _ in range(4):
            session.process(self.frame)
        self.assertEqual(session.take_pending_captures(), [])
        self.assertEqual(self.pipeline.build_calls, [17])

    def test_reset_forgets_a_partial_confirmation(self) -> None:
        session = self._session(confirm=3)
        session.process(self.frame)
        session.process(self.frame)
        session.reset()
        session.process(self.frame)
        self.assertEqual(session.take_pending_captures(), [])


class LiveDetectionPayloadTests(unittest.TestCase):
    def test_to_dict_rounds_and_types_every_field(self) -> None:
        payload = LiveDetection(
            track_id=7,
            vehicle_type="motorcycle",
            confidence=0.91234567,
            bbox=[1, 2, 3, 4],
            violation="NO_HELMET",
            helmet=False,
            helmet_confidence=0.87654321,
            helmet_method="model",
            riders=2,
        ).to_dict()
        self.assertEqual(payload["confidence"], 0.9123)
        self.assertEqual(payload["helmet_confidence"], 0.8765)
        self.assertEqual(payload["riders"], 2)
        self.assertEqual(payload["bbox"], [1, 2, 3, 4])


if __name__ == "__main__":
    unittest.main()
