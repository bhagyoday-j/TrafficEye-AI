# AI Pipeline Data Contract

```
Video
  ↓
Vehicle Detector   (YOLO11)
  ↓
Vehicle Tracker    (ByteTrack)
  ↓
Violation Detector (Helmet model + Rule engine)
  ↓
Plate Detector
  ↓
OCR                (EasyOCR / PaddleOCR)
  ↓
Evidence Generator
  ↓
Verification Engine
```

## Stage-by-stage contract

| # | Model | Input | Output | Implementation |
|---|-------|-------|--------|----------------|
| 1 | YOLO Vehicle Detector | Video Frame | Vehicle Bounding Box | `services/vehicle_detector.py` |
| 2 | ByteTrack | Bounding Boxes | Vehicle ID | `services/vehicle_tracker.py` |
| 3 | Helmet Detector | Vehicle Crop | Helmet / No Helmet | `services/helmet_detector.py` |
| 4 | Rule Engine | Vehicle + Helmet Data | Violation Type | `services/violation_rules.py` |
| 5 | Plate Detector | Vehicle Image | Plate Bounding Box | `services/plate_detector.py` |
| 6 | EasyOCR / PaddleOCR | Plate Crop | Plate Number | `services/ocr.py` |
| 7 | Evidence Engine | All Metadata | Violation Record | `services/evidence_generator.py` |
| 8 | Verification Engine | Record + Confidence Scores | Verified Challan | `services/verification.py` |

Orchestration + storage: `services/pipeline.py`, `services/storage.py`.
The dataclasses for every contract live in `services/contracts.py`.

## Model weights

All weights live in `backend/models/` (single source of truth, fetched via
`python scripts/download_models.py`):

| File | Stage | Classes | Trained `imgsz` |
| --- | --- | --- | --- |
| `yolo11n.pt` | Vehicle detector | COCO vehicles (`car`, `motorcycle`, `bus`, `truck`, `bicycle`) | 640 |
| `helmet.pt` | Helmet detector | `With Helmet`, `Without Helmet` | 224 |
| `plate.pt` | Plate detector | `license_plate` | 640 |

Each detector runs at its checkpoint's own training resolution unless
`HELMET_IMGSZ` / `PLATE_IMGSZ` says otherwise - running the 224-trained helmet
model at 640 measurably degrades its verdicts.

## 1. Vehicle Detection (YOLO11)

*Input*: frame image, shape `(640, 640, 3)` RGB pixel values — the model only sees pixels.
Only COCO vehicle classes are kept: `bicycle, car, motorcycle, bus, truck`.

```json
[
  {"class": "motorcycle", "confidence": 0.97, "bbox": [120, 80, 250, 300]},
  {"class": "car", "confidence": 0.95, "bbox": [400, 100, 650, 350]}
]
```

## 2. Vehicle Tracking (ByteTrack)

*Input*: `{"bbox": [120, 80, 250, 300], "class": "motorcycle"}` from every frame.
*Output*: `{"track_id": 17, "class": "motorcycle", "bbox": [120, 80, 250, 300]}`

## 3. Helmet Detection

*Input*: only the cropped bike image, `bike_crop = frame[y1:y2, x1:x2]`.
*Output*: `{"helmet": false, "confidence": 0.96}`

Back-ends: `models/helmet.pt` (fine-tuned `With Helmet` / `Without Helmet`
YOLOv8n) when present, otherwise a documented skin-tone heuristic on the rider
head region so the pipeline always runs. Every result carries `method`
(`model` or `heuristic`) so a reviewer can tell which path produced it.

The checkpoint is a close-range helmet/head detector, so it is run over a few
views of the vehicle - the bare crop (the documented input), a padded region
around it, and optionally the whole frame - and each detection is mapped back to
frame coordinates and *attributed* to the vehicle before use, so a wide view
cannot borrow another rider's head. Running it on the bare bike crop alone finds
nothing on an ordinary traffic photo and silently pushed every image onto the
colour heuristic, which cleared riders who were plainly helmetless. Cases record
`helmet.method` (`model` | `heuristic` | `n/a` | `none`) so you can tell which
back-end decided.

## 4. Violation Rule Engine

*Input*: `{"track_id": 17}` (tracker) + `{"helmet": false}` (helmet detector).
*Output*: `{"violation": "NO_HELMET", "track_id": 17}`

Rules: `NO_HELMET`, `TRIPLE_RIDING`. Add new rules to `DEFAULT_RULES`.

## 5. Number Plate Detection

*Input*: vehicle crop, shape `(640, 640, 3)`.
*Output*: `{"plate_bbox": [200, 150, 320, 200], "confidence": 0.94}`

Back-ends: `models/plate.pt` when present, otherwise a contour/solidity search.

## 6. OCR

*Input*: only the plate image (`MH17AB1234.jpg`).
*Output*: `{"text": "MH17AB1234", "confidence": 0.95}`

Raw text is repaired into the canonical Indian format `SS + RTO(1-2) +
series(1-3) + 4 digits`; the reading requiring the fewest character repairs wins.

## 7. Evidence Generator

*Input*:

```json
{"track_id": 17, "plate": "MH17AB1234", "violation": "NO_HELMET",
 "gps": "19.78,74.47", "time": "10:35 AM"}
```

*Output*:

```json
{"case_id": "CASE001", "plate": "MH17AB1234", "violation": "NO_HELMET", "proof": "proof.jpg"}
```

Artifacts are written to `evidence/<CASE_ID>/` (or `evidence/<CASE_ID>-2/`, `-3`, ...
when a case id is reused, so a cleared database can never overwrite an earlier
case's evidence):

| File | Contents |
| --- | --- |
| `proof.jpg` | The whole frame annotated with the vehicle box, violation label, helmet verdict and plate box |
| `crop.jpg` | The same annotations zoomed onto the vehicle, so the violation stays legible even when the vehicle is small inside a 4K frame |
| `frame.jpg` | The untouched input frame, exposed as `frame_url` so a reviewer can confirm the proof came from the uploaded media |
| `plate.jpg` | The raw plate crop handed to OCR |

Every write is checked: `cv2.imwrite` reports failure with `False` rather than an
exception, so an unchecked call would leave the record pointing at an image that
was never created. Records also expose `proof_available` / `crop_available` /
`frame_available` / `plate_image_available` so a file pruned from disk is
reported instead of rendered as a broken image. Evidence is served with
`Cache-Control: no-store` because case ids are reused across database resets -
a cached image would otherwise appear under a later case's URL.

## 8. Verification Engine

*Input*: `{"helmet_conf": 0.96, "plate_conf": 0.95, "vehicle_conf": 0.97}`
*Output*: `{"status": "VERIFIED"}` or `{"status": "REJECTED"}`

A case is verified only when every confidence clears its threshold **and** the
plate matches the canonical format. Rejections carry machine-readable reasons.

## Final database record

```json
{
  "case_id": "CASE001",
  "vehicle_type": "motorcycle",
  "plate": "MH17AB1234",
  "violation": "NO_HELMET",
  "gps": "19.78,74.47",
  "time": "2026-09-11 10:35",
  "status": "VERIFIED"
}
```

Persisted to `database/challans/challans.db` (SQLite) with a JSON mirror at
`database/challans/CASE001.json`; optionally mirrored to Supabase.
