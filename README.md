# TrafficEye AI - Mobile is Traffic Police

An AI-powered traffic violation detection platform for India. Footage is analysed
by a chain of detection models, a violation is turned into a case with an evidence
package, and a traffic officer reviews it in the dashboard before anything is
issued.

Detection currently covers **NO_HELMET** and **TRIPLE_RIDING**.

**Compliance:** the platform never issues a fine by itself. It produces a
violation report with evidence and pushes it to an officer review workflow -
`REJECTED` until a traffic officer or admin approves it. Every review records who
decided and when.

---

## Repository layout

| Path | What it is |
| --- | --- |
| `backend/` | The AI engine and the HTTP API the dashboard talks to (FastAPI) |
| `frontend/` | The Next.js 15 / React 19 dashboard - live detection, evidence review, analytics |
| `doc/` | Project specification, high-level design and the AI pipeline data contract |
| `backend/models/` | Model weights (git-ignored, fetched by a script) |
| `backend/evidence/` | Evidence artifacts written per case (git-ignored) |

---

## The AI pipeline

```
frame → vehicle detector → tracker → helmet detector → rule engine
      → plate detector → OCR → evidence generator → verification engine
```

| Stage | Model | Input → Output |
| --- | --- | --- |
| 1 Vehicle detector | YOLO11 | frame → `{class, confidence, bbox}` |
| 2 Vehicle tracker | ByteTrack | boxes → stable `track_id` |
| 3 Helmet detector | fine-tuned YOLO11 (heuristic fallback) | vehicle crop → `{helmet, confidence, riders}` |
| 4 Rule engine | rules | vehicle + helmet → `NO_HELMET` / `TRIPLE_RIDING` |
| 5 Plate detector | fine-tuned YOLO11 (contour fallback) | vehicle crop → plate bbox |
| 6 OCR | EasyOCR / PaddleOCR | plate crop → Indian registration number |
| 7 Evidence generator | renderer | all metadata → `proof.jpg`, `crop.jpg`, `frame.jpg`, `plate.jpg` |
| 8 Verification engine | thresholds | record + confidences → `VERIFIED` / `REJECTED` |

Each hand-off has an explicit contract in [`backend/services/contracts.py`](backend/services/contracts.py),
documented in [`doc/AI_PIPELINE_DATA_CONTRACT.md`](doc/AI_PIPELINE_DATA_CONTRACT.md).

The rule engine raises a violation whenever a rule fires; the verification engine
decides whether it is *provable*. Keeping those separate means a real violation is
never silently dropped - it is reported with the reason it failed.

### Evidence artifacts

Per case, under `backend/evidence/<CASE_ID>/`:

| File | Contents |
| --- | --- |
| `proof.jpg` | whole frame with the vehicle box, violation label and plate box |
| `crop.jpg` | the same annotations zoomed on the vehicle - the readable view |
| `frame.jpg` | the untouched input frame, for comparison against the proof |
| `plate.jpg` | the raw plate crop handed to OCR |

Evidence is served with caching disabled, and each case gets its own directory
(`CASE001`, `CASE001-2`, …) so a reused id can never overwrite an earlier case.

---

## Backend

### Run it

```bash
cd backend
python -m venv venv && source venv/Scripts/activate     # Windows
pip install -r requirements.txt
cp .env.example .env
python scripts/download_models.py --verify
uvicorn main:app --reload
```

The service runs without `helmet.pt` / `plate.pt` (falling back to heuristics), but
**without a working OCR engine every case is rejected** as an unreadable plate,
because a challan that cannot name a vehicle is not enforceable.

```bash
python scripts/install_ocr.py --check     # can this machine read a plate?
```

PaddleOCR needs two things this checkout does not give it by default, and both
fail invisibly rather than loudly:

1. **`opencv-contrib-python` must resolve by name.** `paddleocr` imports cleanly
   while PaddleX refuses to build its OCR pipeline, because PaddleX resolves its
   extras through distribution *metadata* and this checkout ships `opencv-python`,
   which provides the same `cv2` module under a different distribution name.
2. **oneDNN must be disabled.** PaddlePaddle 3.x raises
   `ConvertPirAttribute2RuntimeAttribute not support
   [pir::ArrayAttribute<pir::DoubleAttribute>]` from its PIR/oneDNN path on every
   `predict` call for these models - while *construction* still succeeds. The
   reader is therefore built with `enable_mkldnn=False` (see
   `PADDLE_DISABLE_MKLDNN` in `services/ocr.py`). Plate crops are small, so the
   lost acceleration costs nothing next to reading no plate at all.

```bash
python scripts/install_ocr.py           # install what is missing, then read a test plate
python scripts/install_ocr.py --check   # report status only (does not read)
```

The installer handles (1) by installing the `opencv-contrib-python` build that
matches your installed cv2 version, so nothing is downgraded; (2) is handled in
code. It then **reads a rendered plate** instead of only building the engine,
because building it proves nothing - which is exactly how a checkout that could
not read a single plate reported "all OCR dependencies are present".

```bash
python scripts/install_ocr.py --with-opencv-contrib   # the flag that fixes (1)
```

pip has to rewrite `cv2/cv2.pyd` to do it, which fails while any process has cv2
loaded, so stop the server first. Installing `easyocr` and setting
`OCR_ENGINE=easyocr` avoids PaddleX's gate entirely if you prefer.

The dashboard reports the same status: `/live` shows a banner when plates cannot
be read, and `/api/v1/pipeline` returns it as `ocr`.

### API

| Method | Path | Purpose |
| --- | --- | --- |
| `POST` | `/api/v1/auth/login` | Issue a dashboard token |
| `GET` | `/api/v1/auth/me` | The signed-in account |
| `GET` | `/api/v1/pipeline` | The eight-stage input/output contract |
| `POST` | `/api/v1/analyze/frame` | Run the pipeline on one uploaded image |
| `POST` | `/api/v1/analyze/video` | Run the pipeline on an uploaded video |
| `GET` | `/api/v1/challans` | List cases with their evidence availability |
| `GET` | `/api/v1/challans/{case_id}` | One case |
| `POST` | `/api/v1/challans/{case_id}/review` | Officer approve / reject |
| `WS` | `/api/v1/stream/detect` | Live detection: frames in, boxes and verdicts out |
| `GET` | `/evidence/<CASE>/<file>` | Evidence images (no-store) |

Authentication is a single environment-configured account (`ADMIN_EMAIL` /
`ADMIN_PASSWORD`) issuing an HMAC-signed token; `super_admin` and `traffic_officer`
may review a case, `analyst` is read-only. Swapping in a government identity
provider means replacing `api/auth.py:current_user` - the routers already depend on it.

### Configuration

Everything is environment-driven; see [`backend/.env.example`](backend/.env.example).
The values that most affect detection quality:

| Variable | Default | Effect |
| --- | --- | --- |
| `VEHICLE_WEIGHTS` | `yolo11n.pt` | `yolo11s.pt` detects more in crowded or overhead scenes |
| `IMGSZ_MAX` | `960` | raise to `1280` for small or distant vehicles |
| `VEHICLE_CONF` | `0.35` | lower finds more, at the cost of false positives |
| `HELMET_PAD` | `0.30` | context given to the helmet checkpoint |
| `OCR_ENGINE` | `auto` | `paddleocr`, `easyocr` or `none` |
| `VERIFY_*_CONF` | `0.50`–`0.60` | the bar a case must clear to be `VERIFIED` |

### Tests

```bash
cd backend
python -m unittest discover -s tests -t .     # 56 tests
```

Covers plate normalisation, the rule engine, verification, evidence rendering and
storage, orchestration with stubbed models, the auth token and the review
workflow. Runs without model weights and without an OCR engine.

---

## Dashboard

Next.js 15 · React 19 · TypeScript · Tailwind CSS 4 · React Query.

| Screen | Purpose |
| --- | --- |
| `/login` | Sign in; the token is stored locally and re-attached to every request |
| `/live` | **Live detection on your camera**, with boxes drawn over the video |
| `/violations` | The case feed with status and plate filters |
| `/violations/[caseId]` | Full case: confidences, GPS, evidence gallery, approve / reject |
| `/violations/new` | Upload a frame and run the pipeline on demand |
| `/analytics` | Violation mix and hotspot overview |
| `/sources`, `/vehicles`, `/accounts`, `/notifications` | Officer/admin surfaces |

### Live detection

`/live` opens the browser camera, pushes frames to the detector over a WebSocket
(`/api/v1/stream/detect`) and draws the returned boxes and rule verdicts on a
canvas over the video. Tracking is frame to frame, so a vehicle keeps its id and
its label.

A frame budget is the whole design constraint here. The socket therefore runs
only the stages that fit in one:

```
frame → vehicle detector → tracker → helmet verdict → rule engine
```

Plate detection, OCR, evidence rendering, verification and storage are deferred to
a **capture**, which runs the remaining stages against the frame you are looking
at - so the live view stays responsive.

A capture is triggered **automatically**: once a track holds the same violation
for `LIVE_CONFIRM_FRAMES` frames in a row (3 by default), the plate is read and
the challan is stored with its evidence, with no click. One challan per vehicle
per stream, whether it was stored automatically or on request. Set
`LIVE_AUTO_CAPTURE=0` to fall back to clicking a vehicle by hand.

The confirmation count exists because a single frame is not evidence: the helmet
verdict is cached and refreshed every few frames, and a blurred or crowded frame
can flip it, so acting on one frame would issue challans on noise. A click on a
vehicle still works at any time and is never blocked by the automatic path.

Storing a case costs plate detection plus OCR - seconds, against a ~100 ms frame - 
so the socket drains its queue *after* sending the overlay payload for the frame
and announces it with a `capturing` message, which the page shows as "storing
challan for #7". That pause in the overlay is expected, not a stall.

Two details make that work:

* **Per-session tracking.** ByteTrack keeps its state on the shared model
  predictor (`persist=True`), so two streams would overwrite each other's ids. Each
  session gets its own IoU tracker instead (`VehicleTracker.use_model_tracker`).
* **A cached helmet verdict.** The helmet checkpoint runs over three views of the
  vehicle per frame, which dominates the budget, so its verdict is cached per
  track and refreshed every few frames. Cars skip it entirely - the rule cannot
  apply to them, and the rider count it would compute is discarded.

Measured on CPU (a 1080p JPEG, `IMGSZ_MAX=960`): ~3.3 s for the first frame while
weights load, then **~110 ms per frame, about 9 fps**. The default is 4 fps, which
leaves headroom; `--frames` on the check script reports your machine's number.

```bash
cd backend
python scripts/check_live_flow.py --image path/to/traffic.jpg --frames 8
```

It drives the socket exactly as the dashboard does, prints per-frame timings, and
captures a case if the photo shows a vehicle in violation.

Camera access needs a **secure context** - `https` or `localhost`. A phone hitting
the dev server over a plain LAN IP will be refused by the browser, and the page
says so rather than failing silently.

The socket refuses a stream beyond `MAX_CONCURRENT_STREAMS` (4) with close code
`4429` instead of queueing, and requires a token whose role is one of
`super_admin`, `traffic_officer`, `analyst`.

```bash
cd frontend
npm install
cp .env.example .env.local      # set NEXT_PUBLIC_API_URL if the API is not on :8000
npm run dev                     # http://localhost:3000
```

Sign in with `admin@traficeye.local` / `traficeye-admin` unless you changed them.

```bash
npm run typecheck
npm run build
```

---

## Current gaps

Honest state of the build:

* **Wrong-side and red-light detection are not implemented yet.** The rule engine
  ships `NO_HELMET` and `TRIPLE_RIDING`; `WRONG_SIDE` and `RED_LIGHT_JUMP` need the
  geometry and stop-line work before they can be trusted.
* **The vehicle detector is COCO-pretrained.** On dense overhead traffic it misses
  most vehicles; fine-tuning on local footage is the real fix. The live overlay
  inherits this - it can only draw what the detector finds.
* **Plate reading is limited by the plate *box*, not the OCR.** PaddleOCR reads a
  clean Indian plate exactly, at 1.00 confidence. The bundled `plate.pt`
  under-covers it: on a rendered `MH12DE5678` it returned a box missing the left
  third, so OCR saw `L2DE5678`.

  A capture now defends against that itself: the tight crop is read first and
  only trusted if the reading matches the plate format; otherwise the same box is
  retried with `PLATE_CROP_PADS` padding, and finally the whole vehicle crop is
  read (accepted only when it matches the plate format, since a vehicle carries
  other text - stickers, dealer names - that no box vouches for). A format-valid
  read still costs exactly one OCR call, and if nothing validates the most
  confident attempt is kept so the challan records what was seen.

  On real 720p phone footage neither `plate.pt` nor the contour search locates a
  plate at all, and the plate itself lands around **50x20 px** - measured on a
  rider filling a third of a 1280x720 frame. Characters that small are below what
  any recogniser can resolve, which is why the dashboard now asks the camera for
  1080p (2.25x the plate pixels) and crops are enlarged to `OCR_MIN_SIDE` before
  recognition: PaddleOCR resizes its input *down* to a limit and never up, so a
  50 px plate otherwise reaches the recogniser at 50 px. Swapping the checkpoint
  for a trained ANPR model, or filling the frame with the vehicle, remains the
  real fix.
* **`verify_plate_conf` (0.60) gates the OCR's confidence, not the detector's.**
  It used to gate the detector, which is why plates read correctly at 1.00 were
  still `REJECTED`: the bundled `plate.pt` scores anywhere from 0.13 to 0.63 on
  the *same* clean plate depending on crop size, so the box score is not a
  reliable signal of identity. A located box and the format check are still
  required, and `confidences.plate` still records the box score for review.
* **One account, one role.** RBAC exists on the routes but account management
  (`/accounts`) is a placeholder - there is no user table yet.
* **`/analytics`, `/sources` and `/notifications` render placeholders.** The
  backend has no aggregate, source-registry or delivery-log endpoints yet; the
  screens exist so the API work has an obvious home.
* **Live tracking is IoU, not ByteTrack.** ByteTrack keeps state on the shared
  model predictor, so it cannot serve several concurrent streams. A busy scene
  will therefore churn ids where ByteTrack would hold them; per-session model
  instances are the real fix.
* **No video upload in the dashboard.** `/api/v1/analyze/video` exists and is
  exercised from the pipeline test console; the dashboard uploads single frames.
* Evidence and challans live in `backend/evidence/` and SQLite
  (`backend/database/challans/challans.db`) on the local disk. Cloud storage and
  PostgreSQL are the deployment step, not implemented here.

## License

See [LICENSE](LICENSE).
