"""Run the AI pipeline on a local image or video from the command line.

Examples::

    python scripts/run_pipeline.py --source uploads/traffic.mp4 --gps 19.78,74.47
    python scripts/run_pipeline.py --source uploads/bike.jpg --json
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

# Allow running as a plain script: `python scripts/run_pipeline.py ...`
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from services.pipeline import TrafficViolationPipeline  # noqa: E402

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def main() -> int:
    parser = argparse.ArgumentParser(description="TrafficEye AI pipeline runner")
    parser.add_argument("--source", required=True, help="Path to an image or video file")
    parser.add_argument("--gps", default=None, help="GPS string, e.g. 19.78,74.47")
    parser.add_argument("--max-frames", type=int, default=300, help="Max video frames to analyse")
    parser.add_argument("--stride", type=int, default=2, help="Analyse every Nth frame")
    parser.add_argument("--json", action="store_true", help="Print raw JSON only")
    args = parser.parse_args()

    source = Path(args.source)
    if not source.exists():
        print(f"error: source not found: {source}", file=sys.stderr)
        return 2

    pipeline = TrafficViolationPipeline()
    if source.suffix.lower() in IMAGE_SUFFIXES:
        cases = pipeline.process_image(source, gps=args.gps)
    else:
        cases = pipeline.process_video(source, gps=args.gps, max_frames=args.max_frames, stride=args.stride)

    if args.json:
        print(json.dumps(cases, indent=2, default=str))
    else:
        print(f"Processed {source.name}: {len(cases)} violation case(s)")
        for case in cases:
            print(
                f"  {case['case_id']} | {case['vehicle_type']:<10} | {case['plate'] or 'UNREADABLE':<12} | "
                f"{case['violation']:<13} | {case['status']}"
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
