"""Download / consolidate every model weight the pipeline needs.

All weights live in ``backend/models/`` (single source of truth, consumed by
``config.py``):

===========================  ==================================================
File                         Role
===========================  ==================================================
``yolo11n.pt``               Stage 1 - vehicle detector (COCO: car/bike/...)
``helmet.pt``                Stage 3 - helmet vs no_helmet on the rider crop
``plate.pt``                 Stage 5 - number plate detector
===========================  ==================================================

Usage::

    python scripts/download_models.py            # fetch anything missing
    python scripts/download_models.py --force    # re-download everything
    python scripts/download_models.py --verify   # load each weight and print labels

Legacy weights found outside ``models/`` (e.g. ``backend/yolo11n.pt``) are moved
into ``models/`` first, so the repository keeps a single weights directory.
"""
from __future__ import annotations

import argparse
import shutil
import sys
import tempfile
from dataclasses import dataclass, field
from pathlib import Path

import requests

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from config import BASE_DIR, MODELS_DIR  # noqa: E402


@dataclass
class ModelSpec:
    filename: str
    role: str
    urls: list[str] = field(default_factory=list)
    legacy_paths: list[Path] = field(default_factory=list)

    @property
    def dest(self) -> Path:
        return MODELS_DIR / self.filename


# Ultralytics publishes official weights on GitHub releases; Hugging Face hosts
# the community-fine-tuned helmet and plate detectors.
MODELS: list[ModelSpec] = [
    ModelSpec(
        filename="yolo11n.pt",
        role="Vehicle detector (YOLO11, COCO)",
        urls=[
            "https://github.com/ultralytics/assets/releases/download/v8.3.0/yolo11n.pt",
        ],
        legacy_paths=[BASE_DIR / "yolo11n.pt"],
    ),
    ModelSpec(
        filename="helmet.pt",
        role="Helmet detector (helmet / no_helmet)",
        urls=[
            "https://huggingface.co/iam-tsr/yolov8n-helmet-detection/resolve/main/best.pt?download=true",
        ],
    ),
    ModelSpec(
        filename="plate.pt",
        role="Number plate detector",
        urls=[
            "https://huggingface.co/Koushim/yolov8-license-plate-detection/resolve/main/best.pt?download=true",
            "https://huggingface.co/AZIIIIIIIIZ/License-plate-detection/resolve/main/best.pt?download=true",
        ],
    ),
]


def download(url: str, dest: Path, timeout: int = 120) -> None:
    """Stream ``url`` to ``dest`` (written atomically via a temp file)."""
    with requests.get(url, stream=True, timeout=timeout, allow_redirects=True) as response:
        response.raise_for_status()
        total = int(response.headers.get("content-length") or 0)
        dest.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(delete=False, dir=str(dest.parent), suffix=".part") as handle:
            tmp = Path(handle.name)
            downloaded = 0
            for chunk in response.iter_content(chunk_size=1 << 20):
                if not chunk:
                    continue
                handle.write(chunk)
                downloaded += len(chunk)
                if total:
                    pct = downloaded * 100 // total
                    print(f"\r    {downloaded / 1e6:6.1f}/{total / 1e6:.1f} MB ({pct:3d}%)", end="")
        if total:
            print()
        tmp.replace(dest)


def migrate_legacy(spec: ModelSpec) -> bool:
    """Move a weight that lives outside ``models/`` into ``models/``."""
    for legacy in spec.legacy_paths:
        if legacy.exists() and not spec.dest.exists():
            spec.dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.move(str(legacy), str(spec.dest))
            print(f"  moved  {legacy.relative_to(BASE_DIR)} -> {spec.dest.relative_to(BASE_DIR)}")
            return True
        if legacy.exists() and spec.dest.exists():
            legacy.unlink()
            print(f"  removed duplicate {legacy.relative_to(BASE_DIR)}")
            return True
    return False


def remove_stray_weights(specs: list[ModelSpec]) -> None:
    """Delete any ``*.pt`` left outside ``models/`` so only one folder holds weights."""
    keep = {spec.dest.resolve() for spec in specs}
    for path in BASE_DIR.rglob("*.pt"):
        if path.resolve() in keep or "models" in path.parts or "venv" in path.parts or "third_party" in path.parts:
            continue
        path.unlink()
        print(f"  removed stray weight {path.relative_to(BASE_DIR)}")


def verify(spec: ModelSpec) -> None:
    """Load the weight with ultralytics and print the class labels it exposes."""
    from ultralytics import YOLO

    model = YOLO(str(spec.dest))
    names = ", ".join(str(v) for v in model.names.values()) if isinstance(model.names, dict) else str(model.names)
    size_mb = spec.dest.stat().st_size / 1e6
    print(f"  ok     {spec.filename:<12} {size_mb:6.1f} MB | task={model.task} | classes: {names}")


def main() -> int:
    parser = argparse.ArgumentParser(description="Download all pipeline model weights into backend/models/")
    parser.add_argument("--force", action="store_true", help="Re-download even if the file already exists")
    parser.add_argument("--verify", action="store_true", help="Load each weight and print its class labels")
    args = parser.parse_args()

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    failures = 0

    print(f"Model directory: {MODELS_DIR}")
    for spec in MODELS:
        print(f"\n[{spec.filename}] {spec.role}")
        try:
            if spec.dest.exists() and not args.force:
                print(f"  exists {spec.dest.stat().st_size / 1e6:.1f} MB (use --force to re-download)")
            elif not migrate_legacy(spec):
                last_error: Exception | None = None
                for url in spec.urls:
                    try:
                        print(f"  fetch  {url}")
                        download(url, spec.dest)
                        last_error = None
                        break
                    except Exception as exc:  # try the next mirror
                        last_error = exc
                        print(f"  failed {exc}")
                if last_error is not None:
                    raise last_error

            if args.verify:
                verify(spec)
        except Exception as exc:
            failures += 1
            print(f"  ERROR  {exc}")

    print("\nCleaning up weights outside models/ ...")
    remove_stray_weights(MODELS)
    print("Done." if not failures else f"Done with {failures} failure(s).")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
