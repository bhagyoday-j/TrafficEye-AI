# Mobile is Traffic Police

## Overview
**Mobile is Traffic Police** is an innovative project idea that transforms every smartphone user into a decentralized traffic police officer. By leveraging AI/ML technology and smartphone sensors, the app continuously monitors traffic, detects violations, and issues fines directly to offenders. Citizens who report violations earn a commission, creating a win–win system for both the government and the public.

## Features
- 📱 **Citizen-powered monitoring** using smartphones.  
- 🎥 **Continuous video capture** to detect traffic violations.  
- 🔎 **AI-based number plate recognition** for accurate identification.  
- 💰 **Commission system**: 10% to the reporter, 90% to the government.  
- 🌍 **Scalable solution** for cities, towns, and rural areas.  

## AI Pipeline (backend)

The backend implements the full violation-detection pipeline:

```
Video -> Vehicle Detector (YOLO11) -> Vehicle Tracker (ByteTrack)
      -> Violation Detector (helmet + rules) -> Plate Detector -> OCR
      -> Evidence Generator -> Verification Engine -> Challan
```

Each stage has an explicit input/output contract documented in
[`doc/AI_PIPELINE_DATA_CONTRACT.md`](doc/AI_PIPELINE_DATA_CONTRACT.md) and coded in
`backend/services/contracts.py`.

### Models

Every weight lives in `backend/models/` - the only weights directory the code
reads from - and is fetched with:

```bash
cd backend
python scripts/download_models.py --verify
```

| File | Stage | Classes |
| --- | --- | --- |
| `yolo11n.pt` | Vehicle detector (YOLO11) | COCO vehicles |
| `helmet.pt` | Helmet detector | `With Helmet`, `Without Helmet` |
| `plate.pt` | Number plate detector | `license_plate` |

`*.pt` is git-ignored (size), so run the script after cloning. Without them the
pipeline still runs - helmet detection falls back to a skin-tone heuristic and
plate detection to a contour search, each reporting `method: heuristic`.

### Run the API

```bash
cd backend
python -m venv venv && source venv/Scripts/activate   # Windows Git Bash
pip install -r requirements.txt
cp .env.example .env
python scripts/download_models.py
uvicorn main:app --reload
```

Then open **http://127.0.0.1:8000/** for a plain-HTML test console
(`backend/static/index.html`) that loads the pipeline contract, uploads an image
or video, renders the cases with their evidence images, and lists stored challans.

| Endpoint | Purpose |
| --- | --- |
| `GET /` | Test console (plain HTML) |
| `GET /api/v1/pipeline` | The eight-stage data contract |
| `POST /api/v1/analyze/frame` | Analyse an uploaded image |
| `POST /api/v1/analyze/video` | Analyse an uploaded video |
| `GET /api/v1/challans` | List challan records |
| `GET /api/v1/challans/{case_id}` | Fetch one challan |
| `GET /evidence/{case_id}/crop.jpg` | Annotated zoom on the vehicle (the readable view) |
| `GET /evidence/{case_id}/proof.jpg` | Full annotated frame |
| `GET /evidence/{case_id}/frame.jpg` | The untouched input frame - compare it against `proof.jpg` to confirm the evidence came from the media you uploaded |

### If something is not detected

Every analyze response includes a `summary` explaining what the run did - e.g.
`vehicles_tracked: 0` means the vehicle detector found nothing, while
`violations_raised: 1, cases_rejected: 1` means it worked and the verification
engine refused to issue the challan (the reasons are in the case). The console
renders this above the results.

Common causes and fixes:

| Symptom | Cause | Fix |
| --- | --- | --- |
| `vehicles_tracked: 0` | Distant/small vehicles in a high-res frame | Raise `IMGSZ_MAX` (e.g. 1280) |
| `vehicles_tracked: 0` | Poor light, blur, unusual angle | Detection quality is the model's limit - retrain on your footage |
| Violation later in a video is missed | Scan truncated | Leave `max_frames` at `0` and lower the stride |
| All cases `REJECTED`, reason "plate not recognised" | No OCR engine installed | `pip install easyocr` or `pip install paddleocr paddlepaddle` |
| Rider without a helmet reported compliant, `method: heuristic` in the case | The helmet checkpoint found nothing on the crop, so the skin-tone fallback decided | Fixed: the checkpoint is now run over a padded vehicle region and the frame. If it still reports `heuristic`, raise `HELMET_PAD` or fine-tune `models/helmet.pt` |
| `vehicles_tracked: 0` in a crowded or overhead traffic shot | COCO `yolo11n` is too small for dense scenes - verified: even `yolo11s` finds only a handful | Set `VEHICLE_WEIGHTS=yolo11s.pt`, or fine-tune the vehicle detector on your footage |
| Proof image missing / blank in the console | Evidence file was pruned from `evidence/` after the record was written | Re-run the media; responses carry `proof_available` / `crop_available` so a missing file is reported instead of rendered |
| Proof shows a photo you never uploaded | An older case's `proof.jpg` was being served from the browser cache, or from a case whose id was reused after the DB was cleared | Fixed: each case keeps its own `evidence/<CASE_ID>[-n]/` directory, and evidence is served `no-store`. Compare the **Input** column against the proof |

### Run the pipeline from the CLI

```bash
cd backend
python scripts/run_pipeline.py --source uploads/traffic.mp4 --gps 19.78,74.47 --json
```

### Tests

```bash
cd backend
python -m unittest discover -s tests -t . -v
```

Challans are stored in `database/challans/challans.db` (SQLite) with a JSON mirror per case and evidence images under `evidence/<CASE_ID>/` (`proof.jpg`, `crop.jpg`, `frame.jpg`, `plate.jpg`).

## Problem Addressed
- Lack of traffic police presence everywhere.  
- Frequent rule violations leading to accidents.  
- Insufficient proof for enforcement.  

## Objectives
- Reduce accidents and save lives.  
- Encourage discipline and responsibility on roads.  
- Empower citizens with incentives to participate.  

## Future Scope
- Integration with smart city infrastructure.  
- Gamification features (leaderboards, badges).  
- Expansion to detect pollution and vehicle fitness violations.  
- Global adoption potential.  

## Owner
**Idea Owner:** Bhagyoday Jadhav  
**Date of Conception:** 02/09/2026  

---
