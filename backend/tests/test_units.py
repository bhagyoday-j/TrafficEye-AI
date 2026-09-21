"""Unit tests for the individual pipeline stages (no model weights required)."""
from __future__ import annotations

import os
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from services.contracts import (  # noqa: E402
    EvidenceRecord,
    HelmetResult,
    OCRResult,
    PlateDetection,
    TrackedVehicle,
    ViolationEvent,
)
import cv2  # noqa: E402

from services.evidence_generator import MAX_WIDTH, PLATE_COLOR, EvidenceGenerator, write_image  # noqa: E402
from services.helmet_detector import HelmetDetector  # noqa: E402
from services.ocr import OCR_MAX_ZOOM, PlateOCR, clean_text, normalize_plate, upscale_for_ocr  # noqa: E402
from services.plate_detector import PlateDetector  # noqa: E402
from services.storage import ChallanStore  # noqa: E402
from services.verification import VerificationEngine  # noqa: E402
from services.violation_rules import NO_HELMET, TRIPLE_RIDING, ViolationRuleEngine  # noqa: E402


def make_frame(width: int = 640, height: int = 480) -> np.ndarray:
    return np.full((height, width, 3), 60, dtype=np.uint8)


def _colour_pixels(image: np.ndarray, colour, tolerance: int = 40) -> int:
    """Count pixels close to ``colour`` (BGR), used to prove something was drawn."""
    if image is None:
        return 0
    target = np.array(colour, dtype=np.int16)
    diff = np.abs(image.astype(np.int16) - target)
    return int(np.all(diff <= tolerance, axis=2).sum())


class NormalizePlateTests(unittest.TestCase):
    def test_clean_text_strips_symbols(self) -> None:
        self.assertEqual(clean_text(" mh-17 ab 1234 "), "MH17AB1234")

    def test_valid_plate_roundtrips(self) -> None:
        text, valid = normalize_plate("MH17AB1234")
        self.assertTrue(valid)
        self.assertEqual(text, "MH17AB1234")

    def test_already_valid_plate_is_not_altered(self) -> None:
        # 1-digit RTO + 3-letter series is a legal layout, keep it as-is.
        text, valid = normalize_plate("MH1TAB1234")
        self.assertTrue(valid)
        self.assertEqual(text, "MH1TAB1234")

    def test_confused_characters_are_repaired(self) -> None:
        # 'I' at a digit position should become '1' -> MH17AB1234
        text, valid = normalize_plate("MH17ABI234")
        self.assertTrue(valid)
        self.assertEqual(text, "MH17AB1234")

    def test_trailing_letter_is_repaired_to_digit(self) -> None:
        text, valid = normalize_plate("MH17AB123O")
        self.assertTrue(valid)
        self.assertEqual(text, "MH17AB1230")

    def test_garbage_is_invalid(self) -> None:
        text, valid = normalize_plate("HELLO")
        self.assertFalse(valid)
        self.assertEqual(text, "HELLO")


class OcrUpscaleTests(unittest.TestCase):
    """Plates arrive far smaller than OCR can read - see ``upscale_for_ocr``.

    Measured on real 720p phone footage: a rider filling a third of the frame
    leaves a plate around 50x20 px, and PaddleOCR resizes its input down rather
    than up, so the crop reaches the recogniser at exactly that size.
    """

    def test_small_crop_is_enlarged_without_distorting_it(self) -> None:
        small = np.zeros((20, 50, 3), dtype=np.uint8)
        enlarged = upscale_for_ocr(small, min_side=250)
        self.assertEqual(max(enlarged.shape[:2]), 250)
        self.assertAlmostEqual(enlarged.shape[1] / enlarged.shape[0], 50 / 20, places=2)

    def test_large_crop_is_left_to_the_engine(self) -> None:
        big = np.zeros((600, 900, 3), dtype=np.uint8)
        self.assertIs(upscale_for_ocr(big, min_side=320), big)

    def test_zoom_is_bounded(self) -> None:
        tiny = np.zeros((2, 4, 3), dtype=np.uint8)
        enlarged = upscale_for_ocr(tiny, min_side=4000)
        self.assertLessEqual(max(enlarged.shape[:2]), int(4 * OCR_MAX_ZOOM) + 1)

    def test_disabled_and_empty_inputs_are_passed_through(self) -> None:
        small = np.zeros((20, 50, 3), dtype=np.uint8)
        empty = np.zeros((0, 0, 3), dtype=np.uint8)
        self.assertIs(upscale_for_ocr(small, min_side=0), small)
        self.assertIs(upscale_for_ocr(empty, min_side=320), empty)


class OCRFallbackTests(unittest.TestCase):
    def test_engine_none_returns_unavailable(self) -> None:
        result = PlateOCR(engine="none").read(make_frame(120, 40))
        self.assertEqual(result.engine, "unavailable")
        self.assertEqual(result.text, "")
        self.assertEqual(result.confidence, 0.0)


class RuleEngineTests(unittest.TestCase):
    def setUp(self) -> None:
        self.engine = ViolationRuleEngine(min_helmet_conf=0.5)
        self.bike = TrackedVehicle(track_id=17, cls="motorcycle", confidence=0.97, bbox=(120, 80, 250, 300))

    def test_no_helmet_on_motorcycle(self) -> None:
        helmet = HelmetResult(wearing=False, confidence=0.9, method="model")
        events = self.engine.evaluate(self.bike, helmet)
        self.assertEqual([e.violation for e in events], [NO_HELMET])
        self.assertEqual(events[0].track_id, 17)

    def test_helmet_wearing_produces_no_violation(self) -> None:
        helmet = HelmetResult(wearing=True, confidence=0.98, method="model")
        self.assertEqual(self.engine.evaluate(self.bike, helmet), [])

    def test_car_ignores_helmet_rule(self) -> None:
        car = TrackedVehicle(track_id=4, cls="car", confidence=0.95, bbox=(400, 100, 650, 350))
        helmet = HelmetResult(wearing=False, confidence=0.9, method="model")
        self.assertEqual(self.engine.evaluate(car, helmet), [])

    def test_triple_riding(self) -> None:
        helmet = HelmetResult(wearing=False, confidence=0.9, method="model", rider_count=3)
        events = self.engine.evaluate(self.bike, helmet)
        self.assertIn(TRIPLE_RIDING, [e.violation for e in events])

    def test_low_confidence_is_suppressed(self) -> None:
        helmet = HelmetResult(wearing=False, confidence=0.3, method="heuristic")
        self.assertEqual(self.engine.evaluate(self.bike, helmet), [])


class VerificationTests(unittest.TestCase):
    def setUp(self) -> None:
        self.engine = VerificationEngine()

    def _record(self, plate: str, confidences: dict[str, float]) -> EvidenceRecord:
        return EvidenceRecord(
            case_id="CASE001",
            track_id=17,
            vehicle_type="motorcycle",
            violation=NO_HELMET,
            plate=plate,
            gps="19.78,74.47",
            time="2026-09-11 10:35",
            proof="proof.jpg",
            confidences=confidences,
        )

    def test_verified_record(self) -> None:
        record = self._record("MH17AB1234", {"vehicle": 0.97, "helmet": 0.96, "plate": 0.95, "ocr": 0.95})
        verdict = self.engine.verify(record)
        self.assertEqual(verdict.status, "VERIFIED")
        self.assertEqual(verdict.reasons, [])

    def test_rejected_on_weak_helmet_confidence(self) -> None:
        record = self._record("MH17AB1234", {"vehicle": 0.97, "helmet": 0.40, "plate": 0.95, "ocr": 0.95})
        verdict = self.engine.verify(record)
        self.assertEqual(verdict.status, "REJECTED")
        self.assertTrue(any("helmet" in reason for reason in verdict.reasons))

    def test_rejected_on_malformed_plate(self) -> None:
        record = self._record("ABC", {"vehicle": 0.97, "helmet": 0.96, "plate": 0.95, "ocr": 0.95})
        verdict = self.engine.verify(record)
        self.assertEqual(verdict.status, "REJECTED")
        self.assertTrue(any("format" in reason for reason in verdict.reasons))

    def test_a_confident_read_verifies_despite_a_weak_plate_box(self) -> None:
        """Regression: gating on the detector's confidence rejected correct reads.

        The bundled ``plate.pt`` reports ~0.40 on a clean Indian plate that the
        reader then returns exactly at 0.97. Judging the plate stage on the box
        left every real capture REJECTED with "plate confidence 0.40 < 0.60".
        """
        record = self._record("MH12DE5678", {"vehicle": 0.91, "helmet": 0.88, "plate": 0.40, "ocr": 0.97})
        verdict = self.engine.verify(record)
        self.assertEqual(verdict.status, "VERIFIED", verdict.reasons)
        self.assertEqual(verdict.reasons, [])

    def test_rejected_on_weak_ocr_confidence(self) -> None:
        record = self._record("MH12DE5678", {"vehicle": 0.91, "helmet": 0.88, "plate": 0.90, "ocr": 0.30})
        verdict = self.engine.verify(record)
        self.assertEqual(verdict.status, "REJECTED")
        self.assertTrue(any("OCR confidence" in reason for reason in verdict.reasons))

    def test_rejected_when_no_plate_box_was_located(self) -> None:
        record = self._record("MH12DE5678", {"vehicle": 0.91, "helmet": 0.88, "plate": 0.0, "ocr": 0.97})
        verdict = self.engine.verify(record)
        self.assertEqual(verdict.status, "REJECTED")
        self.assertTrue(any("no plate located" in reason for reason in verdict.reasons))


class AuthTests(unittest.TestCase):
    """The dashboard needs an authenticated reviewer before a fine is issued."""

    def test_token_round_trips_with_its_role(self) -> None:
        from api.auth import create_token, decode_token

        token, expires_in = create_token("officer@example.in", "traffic_officer")
        claims = decode_token(token)
        self.assertEqual(claims["sub"], "officer@example.in")
        self.assertEqual(claims["role"], "traffic_officer")
        self.assertEqual(expires_in, 8 * 60 * 60)

    def test_tampered_token_is_rejected(self) -> None:
        from fastapi import HTTPException

        from api.auth import create_token, decode_token

        token, _ = create_token("officer@example.in", "traffic_officer")
        payload = token.split(".")[1]
        forged = f"{token.split('.')[0]}.{payload}.{'A' * 40}"
        with self.assertRaises(HTTPException) as caught:
            decode_token(forged)
        self.assertEqual(caught.exception.status_code, 401)

    def test_login_rejects_a_wrong_password(self) -> None:
        from fastapi import HTTPException

        from api.auth import LoginRequest, login

        with self.assertRaises(HTTPException):
            login(LoginRequest(email="admin@traficeye.local", password="wrong"))

    def test_login_issues_a_token_for_the_configured_account(self) -> None:
        from api.auth import LoginRequest, admin_email, login

        response = login(LoginRequest(email=admin_email(), password="traficeye-admin"))
        self.assertEqual(response["token_type"], "bearer")
        self.assertTrue(response["access_token"])
        self.assertEqual(response["user"]["email"], admin_email())
        self.assertIn(response["user"]["role"], ("super_admin", "traffic_officer", "analyst"))


class ReviewEndpointTests(unittest.TestCase):
    """A challan is only enforceable after an officer approves it."""

    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        root = Path(self._tmp.name)
        self.store = ChallanStore(db_path=root / "challans.db", json_dir=root)
        self._previous = None

    def tearDown(self) -> None:
        self.store.close()
        self._tmp.cleanup()

    def _record(self, case_id: str, status: str = "REJECTED") -> dict:
        return EvidenceRecord(
            case_id=case_id,
            track_id=1,
            vehicle_type="motorcycle",
            violation=NO_HELMET,
            plate="MH17AB1234",
            gps="19.78,74.47",
            time="2026-09-11 10:35",
            proof="proof.jpg",
            status=status,
            confidences={"vehicle": 0.97, "helmet": 0.96, "plate": 0.95, "ocr": 0.95},
        ).to_record()

    def test_approve_records_the_reviewer_and_status(self) -> None:
        self.store.save(self._record("CASE001"))
        updated = self.store.review("CASE001", "approve", reviewer="officer@example.in", note="clear plate")
        self.assertIsNotNone(updated)
        assert updated is not None
        self.assertEqual(updated["status"], "APPROVED")
        self.assertEqual(updated["reviewed_by"], "officer@example.in")
        self.assertEqual(updated["review_note"], "clear plate")
        self.assertTrue(updated["reviewed_at"])
        # The decision is persisted, not just returned.
        stored = self.store.get("CASE001")
        assert stored is not None
        self.assertEqual(stored["status"], "APPROVED")
        self.assertEqual(stored["reviewed_by"], "officer@example.in")

    def test_reject_sets_rejected(self) -> None:
        self.store.save(self._record("CASE001"))
        updated = self.store.review("CASE001", "reject", reviewer="officer@example.in")
        assert updated is not None
        self.assertEqual(updated["status"], "REJECTED")

    def test_reviewing_an_unknown_case_returns_none(self) -> None:
        self.assertIsNone(self.store.review("CASE404", "approve", reviewer="officer@example.in"))


class StorageTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        root = Path(self._tmp.name)
        self.store = ChallanStore(db_path=root / "challans.db", json_dir=root)

    def tearDown(self) -> None:
        self.store.close()
        self._tmp.cleanup()

    def _record(self, case_id: str) -> dict:
        return EvidenceRecord(
            case_id=case_id,
            track_id=17,
            vehicle_type="motorcycle",
            violation=NO_HELMET,
            plate="MH17AB1234",
            gps="19.78,74.47",
            time="2026-09-11 10:35",
            proof="proof.jpg",
            crop="crop.jpg",
            proof_url="/evidence/CASE001/proof.jpg",
            crop_url="/evidence/CASE001/crop.jpg",
            status="VERIFIED",
            confidences={"vehicle": 0.97, "helmet": 0.96, "plate": 0.95, "ocr": 0.95},
        ).to_record()

    def test_sequential_case_ids(self) -> None:
        self.assertEqual(self.store.next_case_id(), "CASE001")
        self.store.save(self._record("CASE001"))
        self.assertEqual(self.store.next_case_id(), "CASE002")

    def test_save_and_read_back(self) -> None:
        self.store.save(self._record("CASE001"))
        stored = self.store.get("CASE001")
        assert stored is not None
        self.assertEqual(stored["plate"], "MH17AB1234")
        self.assertEqual(stored["status"], "VERIFIED")
        self.assertEqual(stored["confidences"]["helmet"], 0.96)  # JSON decoded back to dict
        self.assertEqual(stored["crop"], "crop.jpg")
        self.assertEqual(stored["crop_url"], "/evidence/CASE001/crop.jpg")
        self.assertEqual(self.store.count(), 1)
        self.assertEqual(len(self.store.list(status="VERIFIED")), 1)
        self.assertTrue((Path(self._tmp.name) / "CASE001.json").exists())

    def test_final_record_has_required_fields(self) -> None:
        record = self._record("CASE001")
        for field in ("case_id", "vehicle_type", "plate", "violation", "gps", "time", "status"):
            self.assertIn(field, record)


class EvidenceGeneratorTests(unittest.TestCase):
    def test_generates_proof_and_metadata(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            generator = EvidenceGenerator(output_dir=Path(tmp))
            frame = make_frame()
            vehicle = TrackedVehicle(track_id=17, cls="motorcycle", confidence=0.97, bbox=(120, 80, 250, 300))
            violation = ViolationEvent(violation=NO_HELMET, track_id=17, vehicle_type="motorcycle", confidence=0.9)
            record = generator.generate(
                frame=frame,
                vehicle=vehicle,
                violation=violation,
                helmet=HelmetResult(wearing=False, confidence=0.96, method="model"),
                plate=PlateDetection(plate_bbox=(20, 40, 120, 70), confidence=0.94),
                ocr=OCRResult(text="MH17AB1234", confidence=0.95, engine="stub", valid_format=True),
                case_id="CASE001",
                gps="19.78,74.47",
                timestamp="2026-09-11 10:35",
            )
            self.assertTrue(Path(record.proof).exists())
            self.assertTrue(Path(record.crop or "").exists())
            self.assertTrue(Path(record.plate_image or "").exists())
            self.assertEqual(record.time, "2026-09-11 10:35")
            self.assertEqual(record.plate, "MH17AB1234")
            self.assertEqual(record.status, "PENDING")
            self.assertGreater(record.confidences["helmet"], 0.0)
            # URLs the test console uses to render the evidence.
            self.assertEqual(record.proof_url, "/evidence/CASE001/proof.jpg")
            self.assertEqual(record.crop_url, "/evidence/CASE001/crop.jpg")
            self.assertEqual(record.plate_image_url, "/evidence/CASE001/plate.jpg")
            self.assertEqual(record.to_record()["proof_url"], "/evidence/CASE001/proof.jpg")
            self.assertEqual(record.to_record()["crop_url"], "/evidence/CASE001/crop.jpg")

    def test_crop_zooms_the_vehicle_out_of_a_large_frame(self) -> None:
        """The whole frame is unreadable for a small vehicle, so a crop is kept."""
        with tempfile.TemporaryDirectory() as tmp:
            generator = EvidenceGenerator(output_dir=Path(tmp))
            frame = make_frame(width=1920, height=1080)
            vehicle = TrackedVehicle(track_id=3, cls="motorcycle", confidence=0.8, bbox=(900, 600, 1060, 760))
            violation = ViolationEvent(violation=NO_HELMET, track_id=3, vehicle_type="motorcycle", confidence=0.9)
            record = generator.generate(frame=frame, vehicle=vehicle, violation=violation, case_id="CASE009")

            crop = cv2.imread(record.crop)
            proof = cv2.imread(record.proof)
            self.assertIsNotNone(crop)
            self.assertIsNotNone(proof)
            # The proof is capped so it can be served inline; the full-resolution
            # original is preserved separately as frame.jpg for audit.
            self.assertEqual(proof.shape[1], MAX_WIDTH)
            frame = cv2.imread(str(Path(record.proof).parent / "frame.jpg"))
            self.assertEqual(frame.shape[:2], (1080, 1920))
            # The vehicle is a small share of the frame but most of the crop.
            self.assertLess(crop.shape[0], proof.shape[0])
            self.assertGreater(crop.shape[1], 160)

    def test_proof_annotates_the_plate_box_when_one_was_detected(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            generator = EvidenceGenerator(output_dir=Path(tmp))
            frame = make_frame()
            vehicle = TrackedVehicle(track_id=17, cls="motorcycle", confidence=0.97, bbox=(120, 80, 250, 300))
            violation = ViolationEvent(violation=NO_HELMET, track_id=17, vehicle_type="motorcycle", confidence=0.9)
            plate = PlateDetection(plate_bbox=(20, 180, 110, 210), confidence=0.94)

            annotated = generator.generate(frame=frame, vehicle=vehicle, violation=violation, plate=plate, case_id="CASE010")
            plain = generator.generate(frame=frame, vehicle=vehicle, violation=violation, case_id="CASE011")

            self.assertGreater(_colour_pixels(cv2.imread(annotated.proof), PLATE_COLOR), 0)
            self.assertEqual(_colour_pixels(cv2.imread(plain.proof), PLATE_COLOR), 0)

    def test_reused_case_id_never_overwrites_an_existing_case(self) -> None:
        """Regression: case ids restart at CASE001 whenever the DB is cleared.

        Writing both cases into ``evidence/CASE001/`` destroyed the first
        image and made ``/evidence/CASE001/proof.jpg`` serve a different photo
        over time, which reads as "the proof is not my input image".
        """
        with tempfile.TemporaryDirectory() as tmp:
            generator = EvidenceGenerator(output_dir=Path(tmp))

            def one_case(colour: tuple[int, int, int]) -> tuple[str, str]:
                frame = np.zeros((480, 640, 3), dtype=np.uint8)
                frame[:, :] = colour
                vehicle = TrackedVehicle(track_id=1, cls="motorcycle", confidence=0.9, bbox=(100, 100, 400, 400))
                violation = ViolationEvent(violation=NO_HELMET, track_id=1, vehicle_type="motorcycle", confidence=0.9)
                record = generator.generate(frame=frame, vehicle=vehicle, violation=violation, case_id="CASE001")
                return record.proof_url or "", record.proof

            first_url, first_path = one_case((20, 40, 180))
            second_url, second_path = one_case((180, 40, 20))

            self.assertNotEqual(first_path, second_path)
            self.assertNotEqual(first_url, second_url)
            # Both cases keep their own evidence on disk.
            self.assertTrue(Path(first_path).exists())
            self.assertTrue(Path(second_path).exists())
            self.assertEqual(len(list(Path(tmp).iterdir())), 2)

    def test_stored_frame_is_the_input_frame(self) -> None:
        """``frame.jpg`` must be the untouched input, not the annotated copy."""
        with tempfile.TemporaryDirectory() as tmp:
            generator = EvidenceGenerator(output_dir=Path(tmp))
            frame = np.zeros((480, 640, 3), dtype=np.uint8)
            frame[:, :] = (10, 120, 240)
            vehicle = TrackedVehicle(track_id=1, cls="motorcycle", confidence=0.9, bbox=(80, 60, 300, 380))
            violation = ViolationEvent(violation=NO_HELMET, track_id=1, vehicle_type="motorcycle", confidence=0.9)
            record = generator.generate(frame=frame, vehicle=vehicle, violation=violation, case_id="CASE001")

            stored = cv2.imread(str(Path(record.proof).parent / "frame.jpg"))
            proof = cv2.imread(record.proof)
            self.assertIsNotNone(stored)
            # Identical up to JPEG compression (the write is lossy).
            self.assertLess(float(np.mean(np.abs(stored.astype(np.int16) - frame.astype(np.int16)))), 2.0)
            self.assertEqual(record.frame_url, "/evidence/CASE001/frame.jpg")
            # The annotation really did change the proof, so the two differ.
            self.assertGreater(float(np.mean(np.abs(proof.astype(np.int16) - frame.astype(np.int16)))), 0.0)

    def test_unwritable_proof_raises_instead_of_faking_a_case(self) -> None:
        """``cv2.imwrite`` returns False rather than raising, so check it."""
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(OSError):
                write_image(Path(tmp) / "proof.not-an-image-format", make_frame())

    def test_empty_frame_is_refused(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(OSError):
                write_image(Path(tmp) / "proof.jpg", np.zeros((0, 0, 3), dtype=np.uint8))


class PlateDetectorHeuristicTests(unittest.TestCase):
    def test_detects_drawn_plate_region(self) -> None:
        import cv2

        crop = np.full((400, 500, 3), 90, dtype=np.uint8)
        # Draw a bright plate-like rectangle (aspect ~4:1) with a dark border.
        cv2.rectangle(crop, (120, 250), (400, 320), (245, 245, 245), -1)
        cv2.rectangle(crop, (120, 250), (400, 320), (20, 20, 20), 3)
        for x in range(140, 390, 28):
            cv2.line(crop, (x, 262), (x, 308), (20, 20, 20), 4)

        detection = PlateDetector(cfg=None).detect(crop)
        self.assertIsNotNone(detection)
        assert detection is not None
        x1, y1, x2, y2 = detection.plate_bbox
        self.assertGreater(x2 - x1, y2 - y1)  # plate must be wider than tall


class PlateDetectorModelPrecedenceTests(unittest.TestCase):
    """Regression: a trained detection must not be replaced by a contour guess.

    The heuristic scores its guesses generously (0.35-0.85), so on a real photo a
    fabricated box outscored - and replaced - the checkpoint's genuine detection.
    At 0.755 it also cleared ``verify_plate_conf``, meaning the *guess* was the
    box a challan could have been issued on.
    """

    @staticmethod
    def _box(conf: float, xyxy: list):
        import types

        # ``.tolist()`` mirrors the torch tensor the real checkpoint returns.
        return types.SimpleNamespace(
            conf=[conf],
            xyxy=[types.SimpleNamespace(tolist=lambda: list(xyxy))],
        )

    def _detector(self, boxes: list) -> PlateDetector:
        """A detector whose checkpoint returns canned ``boxes``, loading no weights."""
        import types

        with tempfile.NamedTemporaryFile(suffix=".pt", delete=False) as handle:
            self.addCleanup(os.unlink, handle.name)
            weights = Path(handle.name)

        detector = PlateDetector(weights=weights)
        self.assertTrue(detector.has_model, "the stubbed checkpoint must look installed")

        class StubModel:
            def predict(self, **kwargs):  # noqa: ANN003, ANN201
                return [types.SimpleNamespace(boxes=boxes)]

        detector._model = StubModel()  # type: ignore[assignment]
        return detector

    @staticmethod
    def _plate_like_crop() -> np.ndarray:
        """A crop the contour search *would* report on, to prove it was not used."""
        crop = np.full((400, 500, 3), 90, dtype=np.uint8)
        cv2.rectangle(crop, (120, 250), (400, 320), (245, 245, 245), -1)
        cv2.rectangle(crop, (120, 250), (400, 320), (20, 20, 20), 3)
        return crop

    def test_weak_checkpoint_box_beats_the_contour_search(self) -> None:
        detector = self._detector([self._box(0.13, [458, 336, 605, 396])])
        detection = detector.detect(self._plate_like_crop())
        self.assertIsNotNone(detection)
        assert detection is not None
        self.assertEqual(detection.method, "model")
        self.assertAlmostEqual(detection.confidence, 0.13, places=4)
        self.assertEqual(tuple(detection.plate_bbox), (458, 336, 605, 396))

    def test_contour_search_still_answers_when_the_checkpoint_finds_nothing(self) -> None:
        detector = self._detector([])
        detection = detector.detect(self._plate_like_crop())
        self.assertIsNotNone(detection)
        assert detection is not None
        self.assertEqual(detection.method, "heuristic")


class PaddleReaderArgumentsTests(unittest.TestCase):
    """Regression: PaddleOCR must be built with oneDNN disabled.

    PaddlePaddle 3.x raises ``ConvertPirAttribute2RuntimeAttribute not support
    [pir::ArrayAttribute<pir::DoubleAttribute>]`` from its oneDNN path on every
    ``predict`` call for these models - while construction succeeds. A reader
    built with default arguments therefore reads no plate, ever, and no import
    check or availability probe reveals it.
    """

    def test_reader_is_built_with_onednn_disabled(self) -> None:
        import sys
        import types
        import unittest.mock

        from services import ocr as ocr_module

        captured: list[dict] = []
        stub = types.ModuleType("paddleocr")
        stub.PaddleOCR = lambda **kwargs: captured.append(kwargs) or object()  # type: ignore[attr-defined]

        with unittest.mock.patch.dict(sys.modules, {"paddleocr": stub}):
            ocr_module.build_paddleocr(["en"])

        self.assertTrue(captured, "PaddleOCR should have been constructed once")
        self.assertIs(captured[0].get("enable_mkldnn"), False)
        self.assertEqual(captured[0].get("lang"), "en")


class HelmetModelViewTests(unittest.TestCase):
    """Regression: the helmet checkpoint used to be shown only the bare bike crop.

    On a real traffic photo that finds nothing at all, so every image silently
    fell through to the skin-tone heuristic - which cleared riders who were
    plainly helmetless. These tests pin the multi-view behaviour.
    """

    FRAME = np.full((480, 640, 3), 60, dtype=np.uint8)
    VEHICLE = TrackedVehicle(track_id=1, cls="motorcycle", confidence=0.9, bbox=(200, 150, 300, 250))
    CROP_SHAPE = (100, 100)
    PADDED_SHAPE = (160, 160)  # (200,150,300,250) grown by 30%
    FRAME_SHAPE = (480, 640)

    def _detector(self, answers: dict) -> tuple[HelmetDetector, list]:
        """A detector whose model is replaced by canned, per-view answers."""
        with tempfile.NamedTemporaryFile(suffix=".pt", delete=False) as handle:
            self.addCleanup(os.unlink, handle.name)
        detector = HelmetDetector(weights=Path(handle.name))
        detector._model = object()  # never load real weights
        calls: list[tuple[int, int]] = []

        def fake_infer(view: np.ndarray):
            calls.append(view.shape[:2])
            return answers.get(view.shape[:2], [])

        detector._infer = fake_infer  # type: ignore[method-assign]
        return detector, calls

    def _detect(self, answers: dict):
        detector, calls = self._detector(answers)
        return detector.detect(self.FRAME, self.VEHICLE.bbox, self.VEHICLE.cls), calls

    def test_padded_region_is_one_of_the_views(self) -> None:
        result, calls = self._detect({})
        self.assertIn(self.PADDED_SHAPE, calls)
        self.assertGreater(max(calls)[0] * max(calls)[1], self.CROP_SHAPE[0] * self.CROP_SHAPE[1])
        # Nothing detected anywhere -> the heuristic still answers.
        self.assertEqual(result.method, "heuristic")

    def test_bare_head_in_the_padded_region_is_reported_by_the_model(self) -> None:
        answers = {self.PADDED_SHAPE: [("without_helmet", 0.76, (60, 60, 100, 100))]}
        result, _ = self._detect(answers)
        self.assertEqual(result.method, "model")
        self.assertFalse(result.wearing)
        self.assertAlmostEqual(result.confidence, 0.76, places=4)

    def test_a_detection_in_frame_coordinates_is_mapped_and_attributed(self) -> None:
        answers = {self.FRAME_SHAPE: [("without_helmet", 0.80, (235, 185, 265, 215))]}
        result, _ = self._detect(answers)
        self.assertEqual(result.method, "model")
        self.assertFalse(result.wearing)

    def test_another_riders_head_is_not_attributed_to_this_vehicle(self) -> None:
        """A whole-frame view also sees other people; do not borrow their head."""
        answers = {self.FRAME_SHAPE: [("without_helmet", 0.99, (10, 10, 60, 60))]}
        result, _ = self._detect(answers)
        self.assertEqual(result.method, "heuristic")
        self.assertTrue(result.wearing)  # grey frame: no skin tone in the head area

    def test_model_failure_falls_back_to_the_heuristic(self) -> None:
        detector, _ = self._detector({})
        detector._infer = lambda view: (_ for _ in ()).throw(RuntimeError("boom"))  # type: ignore[method-assign]
        # A failure must be reported, not swallowed silently.
        with self.assertLogs("services.helmet_detector", level="WARNING"):
            result = detector.detect(self.FRAME, self.VEHICLE.bbox, self.VEHICLE.cls)
        self.assertEqual(result.method, "heuristic")

    def test_helmet_label_beats_bare_head_when_both_are_seen(self) -> None:
        answers = {
            self.PADDED_SHAPE: [("with_helmet", 0.70, (60, 60, 100, 100))],
            self.FRAME_SHAPE: [("without_helmet", 0.30, (235, 185, 265, 215))],
        }
        result, _ = self._detect(answers)
        self.assertEqual(result.method, "model")
        self.assertTrue(result.wearing)

    def test_non_two_wheeler_is_never_flagged(self) -> None:
        detector, _ = self._detector({})
        result = detector.detect(self.FRAME, self.VEHICLE.bbox, "car")
        self.assertTrue(result.wearing)
        self.assertEqual(result.method, "n/a")


class EvidenceAvailabilityTests(unittest.TestCase):
    """A record must report evidence that was pruned from disk, not link to it."""

    def test_flags_missing_proof_files(self) -> None:
        from api.routes import _with_evidence_availability

        with tempfile.TemporaryDirectory() as tmp:
            case_dir = Path(tmp) / "CASE001"
            case_dir.mkdir()
            present = case_dir / "proof.jpg"
            present.write_bytes(b"not really a jpeg")
            (case_dir / "frame.jpg").write_bytes(b"not really a jpeg")
            record = {
                "case_id": "CASE001",
                "proof": str(present),
                "crop": str(case_dir / "deleted.jpg"),
                "plate_image": None,
            }

            enriched = _with_evidence_availability(record)
            self.assertTrue(enriched["proof_available"])
            self.assertFalse(enriched["crop_available"])
            self.assertFalse(enriched["plate_image_available"])
            # The input frame sits beside the proof and is exposed for review.
            self.assertTrue(enriched["frame_available"])
            self.assertEqual(enriched["frame_url"], "/evidence/CASE001/frame.jpg")
            # The stored record is returned as a copy, never mutated in place.
            self.assertNotIn("proof_available", record)


if __name__ == "__main__":
    unittest.main()
