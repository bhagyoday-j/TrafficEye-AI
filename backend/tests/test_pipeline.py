"""End-to-end orchestration tests for ``TrafficViolationPipeline``.

The heavy model stages are replaced with deterministic stubs so the control
flow, data contract hand-offs, evidence storage and verification logic can be
tested without downloading weights or an OCR engine.
"""
from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from services.contracts import HelmetResult, OCRResult, PlateDetection, TrackedVehicle  # noqa: E402
from services.evidence_generator import EvidenceGenerator  # noqa: E402
from services.pipeline import TrafficViolationPipeline  # noqa: E402
from services.storage import ChallanStore  # noqa: E402

BIKE = TrackedVehicle(track_id=17, cls="motorcycle", confidence=0.97, bbox=(120, 80, 250, 300))


class StubTracker:
    def __init__(self) -> None:
        self.frames_seen = 0

    def update(self, frame):  # noqa: ANN001
        self.frames_seen += 1
        return [BIKE]

    def reset(self) -> None:
        self.frames_seen = 0


class StubHelmetDetector:
    def __init__(self, result: HelmetResult) -> None:
        self.result = result

    def detect(self, frame, bbox, vehicle_cls="motorcycle"):  # noqa: ANN001
        return self.result


class StubPlateDetector:
    def __init__(self, detection: PlateDetection | None) -> None:
        self.detection = detection

    def detect(self, crop):  # noqa: ANN001
        return self.detection

    def crop_plate(self, crop, detection):  # noqa: ANN001
        if self.detection is None:
            return None
        x1, y1, x2, y2 = detection.plate_bbox
        return crop[y1:y2, x1:x2]


class StubOCR:
    def __init__(self, result: OCRResult) -> None:
        self.result = result

    def read(self, image):  # noqa: ANN001
        return self.result


class PipelineTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        root = Path(self._tmp.name)
        self.store = ChallanStore(db_path=root / "challans.db", json_dir=root)
        self.evidence = EvidenceGenerator(output_dir=root / "evidence")
        self.frame = np.full((480, 640, 3), 70, dtype=np.uint8)

    def tearDown(self) -> None:
        self.store.close()
        self._tmp.cleanup()

    def _build(self, helmet: HelmetResult, plate: PlateDetection | None, ocr: OCRResult) -> TrafficViolationPipeline:
        return TrafficViolationPipeline(
            tracker=StubTracker(),
            helmet_detector=StubHelmetDetector(helmet),
            plate_detector=StubPlateDetector(plate),
            ocr=StubOCR(ocr),
            evidence=self.evidence,
            store=self.store,
        )

    def test_no_helmet_case_is_verified_and_stored(self) -> None:
        pipeline = self._build(
            helmet=HelmetResult(wearing=False, confidence=0.96, method="model"),
            plate=PlateDetection(plate_bbox=(20, 40, 120, 70), confidence=0.94),
            ocr=OCRResult(text="MH17AB1234", confidence=0.95, engine="stub", valid_format=True),
        )
        cases = pipeline.process_frame(self.frame, gps="19.78,74.47", timestamp="2026-09-11 10:35")

        self.assertEqual(len(cases), 1)
        case = cases[0]
        self.assertEqual(case["violation"], "NO_HELMET")
        self.assertEqual(case["vehicle_type"], "motorcycle")
        self.assertEqual(case["plate"], "MH17AB1234")
        self.assertEqual(case["gps"], "19.78,74.47")
        self.assertEqual(case["status"], "VERIFIED")
        self.assertEqual(case["case_id"], "CASE001")
        self.assertTrue(Path(case["proof"]).exists())
        self.assertEqual(case["proof_url"], "/evidence/CASE001/proof.jpg")
        self.assertIsNotNone(self.store.get("CASE001"))
        # The stored record keeps the console-friendly URL too.
        stored = self.store.get("CASE001")
        self.assertEqual(stored["proof_url"], "/evidence/CASE001/proof.jpg")

    def test_helmet_wearing_produces_no_case(self) -> None:
        pipeline = self._build(
            helmet=HelmetResult(wearing=True, confidence=0.98, method="model"),
            plate=PlateDetection(plate_bbox=(20, 40, 120, 70), confidence=0.94),
            ocr=OCRResult(text="MH17AB1234", confidence=0.95, engine="stub", valid_format=True),
        )
        self.assertEqual(pipeline.process_frame(self.frame), [])
        self.assertEqual(self.store.count(), 0)

    def test_unreadable_plate_is_rejected(self) -> None:
        pipeline = self._build(
            helmet=HelmetResult(wearing=False, confidence=0.96, method="model"),
            plate=PlateDetection(plate_bbox=(20, 40, 120, 70), confidence=0.35),
            ocr=OCRResult(text="", confidence=0.20, engine="unavailable", valid_format=False),
        )
        cases = pipeline.process_frame(self.frame)
        self.assertEqual(len(cases), 1)
        self.assertEqual(cases[0]["status"], "REJECTED")
        self.assertTrue(cases[0]["reasons"])

    def test_track_cooldown_prevents_duplicate_challans(self) -> None:
        pipeline = self._build(
            helmet=HelmetResult(wearing=False, confidence=0.96, method="model"),
            plate=PlateDetection(plate_bbox=(20, 40, 120, 70), confidence=0.94),
            ocr=OCRResult(text="MH17AB1234", confidence=0.95, engine="stub", valid_format=True),
        )
        self.assertEqual(len(pipeline.process_frame(self.frame, frame_index=0)), 1)
        self.assertEqual(pipeline.process_frame(self.frame, frame_index=10), [])
        self.assertEqual(len(pipeline.process_frame(self.frame, frame_index=500)), 1)
        self.assertEqual(self.store.count(), 2)

    def test_missing_plate_detection_still_records_case(self) -> None:
        pipeline = self._build(
            helmet=HelmetResult(wearing=False, confidence=0.96, method="model"),
            plate=None,
            ocr=OCRResult(text="", confidence=0.0, engine="unavailable", valid_format=False),
        )
        cases = pipeline.process_frame(self.frame)
        self.assertEqual(len(cases), 1)
        self.assertEqual(cases[0]["plate"], "")
        self.assertEqual(cases[0]["status"], "REJECTED")

    def test_independent_sessions_do_not_suppress_each_other(self) -> None:
        """Regression: a reused pipeline must not hide the 2nd upload.

        The tracker and cooldown map are stateful, so processing a second,
        unrelated frame without starting a new session used to return zero
        cases even though the frame was identical to the first.
        """
        pipeline = self._build(
            helmet=HelmetResult(wearing=False, confidence=0.96, method="model"),
            plate=PlateDetection(plate_bbox=(20, 40, 120, 70), confidence=0.94),
            ocr=OCRResult(text="MH17AB1234", confidence=0.95, engine="stub", valid_format=True),
        )
        self.assertEqual(len(pipeline.run(self.frame)), 1)
        self.assertEqual(len(pipeline.run(self.frame)), 1)  # used to be 0
        self.assertEqual(len(pipeline.run(self.frame)), 1)
        self.assertEqual(self.store.count(), 3)

    def test_per_frame_processing_still_dedupes_within_one_session(self) -> None:
        pipeline = self._build(
            helmet=HelmetResult(wearing=False, confidence=0.96, method="model"),
            plate=PlateDetection(plate_bbox=(20, 40, 120, 70), confidence=0.94),
            ocr=OCRResult(text="MH17AB1234", confidence=0.95, engine="stub", valid_format=True),
        )
        pipeline.begin_session()
        self.assertEqual(len(pipeline.process_frame(self.frame, frame_index=0)), 1)
        self.assertEqual(pipeline.process_frame(self.frame, frame_index=5), [])

    def test_run_stats_explain_a_no_case_result(self) -> None:
        pipeline = self._build(
            helmet=HelmetResult(wearing=True, confidence=0.98, method="model"),
            plate=PlateDetection(plate_bbox=(20, 40, 120, 70), confidence=0.94),
            ocr=OCRResult(text="MH17AB1234", confidence=0.95, engine="stub", valid_format=True),
        )
        pipeline.run(self.frame)
        stats = pipeline.stats.to_dict()
        self.assertEqual(stats["frames_scanned"], 1)
        self.assertEqual(stats["vehicles_tracked"], 1)
        self.assertEqual(stats["violations_raised"], 0)  # compliant rider
        self.assertEqual(stats["cases_created"], 0)

    def test_describe_lists_eight_stages(self) -> None:
        stages = TrafficViolationPipeline.describe()
        self.assertEqual(len(stages), 8)
        self.assertEqual(stages[0]["input"], "Video Frame")
        self.assertEqual(stages[-1]["output"], "Verified Challan")


if __name__ == "__main__":
    unittest.main()
