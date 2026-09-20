"""Drive the live detection socket like the dashboard does, and report timings.

Not a unit test - it needs real model weights, so it lives here rather than in
``tests/``. It is the only way to answer the questions the browser will ask:

* does a real JPEG produce real detections, and how long does each frame take?
* does ``capture`` produce a challan with evidence on disk?

Usage::

    cd backend
    python scripts/check_live_flow.py --image path/to/traffic.jpg --frames 12

The frame timing printed here is what sets a sensible default for the dashboard's
"frames per second pushed to the detector" setting.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import cv2  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402

from api.auth import admin_email  # noqa: E402
from main import app  # noqa: E402
from services.contracts import ViolationEvent  # noqa: E402


class ForceViolationRules:
    """A rule engine that raises NO_HELMET for any two-wheeler it is shown.

    Only used with ``--force-violation``. The repository ships no photograph of a
    helmetless rider, so this is how the *capture* half of the live flow - plate
    detection, OCR, evidence rendering, verification and storage - can still be
    exercised against the real models on a real image. It deliberately does not
    stand in for the detector or the helmet checkpoint, which stay real.
    """

    def __init__(self, original) -> None:
        self.original = original
        self.forced = 0

    def evaluate(self, vehicle, helmet):  # noqa: ANN001
        events = self.original.evaluate(vehicle, helmet)
        if events:
            return events
        if vehicle.cls not in ("motorcycle", "bicycle"):
            return []
        self.forced += 1
        return [
            ViolationEvent(
                violation="NO_HELMET",
                track_id=vehicle.track_id,
                vehicle_type=vehicle.cls,
                confidence=vehicle.confidence,
                detail="forced by check_live_flow.py --force-violation",
            )
        ]


def main() -> int:
    parser = argparse.ArgumentParser(description="Exercise the live detection WebSocket")
    parser.add_argument("--image", required=True, help="A traffic photo to stream as frames")
    parser.add_argument("--frames", type=int, default=12, help="How many frames to push")
    parser.add_argument("--gps", default="19.78,74.47")
    parser.add_argument("--password", default="traficeye-admin")
    parser.add_argument(
        "--force-violation",
        action="store_true",
        help="Treat any detected two-wheeler as a NO_HELMET violation, to exercise capture",
    )
    args = parser.parse_args()

    image_path = Path(args.image)
    if not image_path.exists():
        print(f"image not found: {image_path}")
        return 2

    frame = cv2.imread(str(image_path))
    if frame is None:
        print(f"could not decode {image_path}")
        return 2
    ok, buffer = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), 70])
    if not ok:
        print("could not encode the frame as JPEG")
        return 2
    payload = buffer.tobytes()
    print(f"frame: {frame.shape[1]}x{frame.shape[0]}, {len(payload) / 1024:.0f} KB as JPEG")

    if args.force_violation:
        # Applied to the process-wide pipeline, which both the socket and the REST
        # routes resolve through, so the whole flow sees the same rules.
        from services.pipeline import get_pipeline

        pipeline = get_pipeline()
        pipeline.rules = ForceViolationRules(pipeline.rules)
        print("rules: forcing NO_HELMET on any two-wheeler (diagnostic mode)")

    with TestClient(app) as client:
        login = client.post(
            "/api/v1/auth/login",
            json={"email": admin_email(), "password": args.password},
        )
        if login.status_code != 200:
            print("login failed:", login.status_code, login.text)
            return 1
        token = login.json()["access_token"]
        print("authenticated as", login.json()["user"]["email"], f"({login.json()['user']['role']})")

        url = f"/api/v1/stream/detect?token={token}&gps={args.gps}"
        with client.websocket_connect(url) as socket:
            ready = socket.receive_json()
            print("ready:", ready["type"], "| role", ready["role"], "| helmet refresh every",
                  ready["helmet_refresh_frames"], "frames")
            print("stages:", " -> ".join(ready["stages"]))

            timings: list[float] = []
            last_detections: list[dict] = []
            for index in range(args.frames):
                started = time.perf_counter()
                socket.send_bytes(payload)
                message = socket.receive_json()
                elapsed = (time.perf_counter() - started) * 1000
                if message["type"] != "detections":
                    print(f"  frame {index}: unexpected {message}")
                    continue
                timings.append(elapsed)
                last_detections = message["detections"]
                vehicles = ", ".join(
                    f"#{d['track_id']} {d['vehicle_type']}"
                    + (f" -> {d['violation']}" if d["violation"] else "")
                    for d in last_detections
                )
                print(f"  frame {index + 1:>2}: {elapsed:6.1f} ms  {len(last_detections)} vehicle(s)  {vehicles}")

            if timings:
                # The first frame includes the one-off model load (seconds on CPU),
                # so averaging it in would understate the steady-state rate by an
                # order of magnitude and mislead whoever tunes the dashboard.
                warmup, *steady = timings
                print(f"\nfirst frame (model load): {warmup:.0f} ms")
                if steady:
                    average = sum(steady) / len(steady)
                    print(
                        f"steady state: min {min(steady):.0f} ms, avg {average:.0f} ms, max {max(steady):.0f} ms"
                    )
                    print(f"=> a sustainable client rate is about {1000 / average:.1f} fps on this machine")

            stats = message.get("stats") if isinstance(message, dict) else None
            print("stats:", json.dumps(stats, indent=2) if stats else "n/a")

            violating = [d for d in last_detections if d["violation"]]
            if not violating:
                two_wheelers = [d for d in last_detections if d["vehicle_type"] in ("motorcycle", "bicycle")]
                print("\nno violating vehicle on the last frame - nothing to capture")
                if two_wheelers:
                    print("a two-wheeler was detected but was not in violation on this frame")
                else:
                    print(
                        "no two-wheeler was detected in this image. The COCO vehicle detector is the "
                        "limit here; retry with a photo that clearly shows a motorcycle or scooter, or "
                        "re-run with --force-violation to exercise the capture stages anyway."
                    )
                return 0

            track_id = violating[0]["track_id"]
            print(f"\ncapturing track #{track_id} ...")
            socket.send_json({"type": "capture", "track_id": track_id, "gps": args.gps})
            reply = socket.receive_json()
            if reply["type"] != "case":
                print("capture failed:", reply)
                return 1

            record = reply["record"]
            print(f"case {record['case_id']} -> {record['status']}")
            print(f"  violation : {record['violation']} ({record['vehicle_type']})")
            print(f"  plate     : {record['plate'] or 'unreadable'}")
            print(f"  reasons   : {record['reasons']}")

            # ``frame.jpg`` has no ``frame`` path on the record - it lives beside
            # the proof and is exposed as ``frame_url``, which is what the review
            # UI actually renders.
            proof = Path(record["proof"]) if record.get("proof") else None
            evidence: dict[str, Path | None] = {
                "proof": proof,
                "crop": Path(record["crop"]) if record.get("crop") else None,
                "frame": (proof.parent / "frame.jpg") if proof else None,
                "plate_image": Path(record["plate_image"]) if record.get("plate_image") else None,
            }
            for kind, path in evidence.items():
                print(f"  {kind:<12}: {'present' if path and path.exists() else 'missing'}")

            if not proof or not proof.exists():
                print("\nFAIL: the captured case has no proof image on disk")
                return 1
            if record["status"] == "REJECTED":
                print(
                    "\nNOTE: the case was rejected, so it is not enforceable - see the reasons above. "
                    "The usual cause is that no OCR engine is available, which the README documents."
                )
            print("\nLIVE FLOW OK")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
