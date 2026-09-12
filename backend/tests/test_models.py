"""Integration checks for the downloaded model weights.

These tests do not run inference - they assert that the weights in
``backend/models/`` are the ones the pipeline expects, so a swapped or
re-downloaded checkpoint cannot silently break a stage.  They are skipped when
``python scripts/download_models.py`` has not been run yet.
"""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from config import MODELS_DIR, settings  # noqa: E402
from services.helmet_detector import NOT_WEARING_LABELS, WEARING_LABELS, HelmetDetector  # noqa: E402
from services.plate_detector import PlateDetector  # noqa: E402
from services.vehicle_detector import VEHICLE_CLASSES, VehicleDetector  # noqa: E402


def class_labels(weights: Path) -> list[str]:
    from ultralytics import YOLO

    model = YOLO(str(weights))
    return [str(name).lower().replace("-", "_").replace(" ", "_") for name in model.names.values()]


class WeightLocationTests(unittest.TestCase):
    def test_all_weights_live_in_models_dir(self) -> None:
        for weights in (settings.vehicle_weights, settings.helmet_weights, settings.plate_weights):
            if weights is None:
                continue
            self.assertEqual(Path(weights).parent.resolve(), MODELS_DIR.resolve())


class VehicleWeightsTests(unittest.TestCase):
    def test_vehicle_weights_expose_coco_vehicle_classes(self) -> None:
        detector = VehicleDetector()
        if not detector.weights_available:
            self.skipTest("run scripts/download_models.py first")
        names = set(detector.model.names.values())
        self.assertTrue(set(VEHICLE_CLASSES) <= names, f"missing vehicle classes in {names}")
        self.assertIn("person", names)  # needed by the rider-count rule


class HelmetWeightsTests(unittest.TestCase):
    def test_helmet_labels_map_to_wearing_or_not_wearing(self) -> None:
        detector = HelmetDetector()
        if not detector.has_model:
            self.skipTest("run scripts/download_models.py first")
        labels = set(class_labels(detector.weights))
        known = WEARING_LABELS | NOT_WEARING_LABELS
        self.assertTrue(labels & known, f"helmet labels {labels} are not recognised by the stage")

    def test_helmet_uses_checkpoint_resolution_by_default(self) -> None:
        # Guard against re-introducing a forced imgsz, which degrades verdicts.
        self.assertEqual(settings.helmet_imgsz, 0)


class PlateWeightsTests(unittest.TestCase):
    def test_plate_weights_load(self) -> None:
        detector = PlateDetector()
        if not detector.has_model:
            self.skipTest("run scripts/download_models.py first")
        self.assertTrue(PlateDetector().model.names)  # class-name agnostic stage

    def test_plate_uses_checkpoint_resolution_by_default(self) -> None:
        self.assertEqual(settings.plate_imgsz, 0)


if __name__ == "__main__":
    unittest.main()
