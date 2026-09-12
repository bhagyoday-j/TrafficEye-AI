"""Install the OCR engine's runtime dependencies without disturbing OpenCV.

Why this exists
---------------
``paddleocr`` declares ``paddlepaddle`` + ``paddlex[ocr-core]``, and ``paddlex``
hard-depends on ``opencv-contrib-python``. On Windows that means pip tries to
uninstall ``opencv-python`` and rewrite ``cv2/cv2.pyd`` - which fails with
``[WinError 5] Access is denied`` whenever a process (e.g. a running uvicorn
server) has cv2 loaded, and leaves the environment unreplaced.

The project already ships OpenCV, and ``opencv-contrib-python`` only adds
extra modules the OCR pipeline does not use, so this script installs the
PaddleOCR stack with ``--no-deps`` and then installs exactly the dependencies
that are actually required - minus any ``opencv*`` distribution.

Usage::

    python scripts/install_ocr.py            # install what is missing
    python scripts/install_ocr.py --check    # only report status
"""
from __future__ import annotations

import argparse
import re
import subprocess
import sys
from pathlib import Path

# Allow running as a plain script: `python scripts/install_ocr.py`
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

PACKAGES = ["paddlepaddle>=3.0.0", "paddleocr>=3.0.0", "paddlex[ocr-core]"]
# Distributions we must not let pip traverse into:
#   opencv*  - already provided by the installed opencv-python build
#   paddlex  - its own metadata depends on opencv-contrib-python, and it is
#              already installed with --no-deps above
SKIP_NAMES = {"opencv-contrib-python", "opencv-python", "opencv-python-headless", "paddlex"}
# Extras of paddlex that the OCR pipeline needs (paddlex[ocr-core]).
TARGET_EXTRAS = {"ocr-core"}
NAME_RE = re.compile(r"^([A-Za-z0-9_.\-]+)\s*(.*)$")
EXTRA_RE = re.compile(r"extra\s*==\s*[\"']([^\"']+)[\"']")


def site_packages() -> Path:
    return Path(sys.prefix) / "Lib" / "site-packages"


def to_install(*packages: str, check: bool = False) -> None:
    cmd = [sys.executable, "-m", "pip", "install", "--no-input"]
    if check:
        cmd.append("--dry-run")
    cmd.extend(packages)
    print("$ " + " ".join(cmd))
    subprocess.run(cmd, check=False)


def requirements_of(dist_prefix: str) -> list[str]:
    """Read ``Requires-Dist`` entries out of an installed distribution."""
    found: list[str] = []
    for metadata in site_packages().glob(f"{dist_prefix}-*.dist-info/METADATA"):
        for line in metadata.read_text(encoding="utf-8", errors="ignore").splitlines():
            if not line.startswith("Requires-Dist:"):
                continue
            requirement = line.split(":", 1)[1].strip()
            body, _, marker = requirement.partition(";")
            if "extra =" in marker:
                # Only pull in the extras this pipeline actually uses.
                extra = EXTRA_RE.search(marker)
                if extra is None or extra.group(1) not in TARGET_EXTRAS:
                    continue
            found.append(body.strip())
    return found


def merge_requirements(requirements: list[str]) -> list[str]:
    """One requirement per distribution, with all version specs combined.

    The metadata contains duplicates (``PyYAML==6.0.2`` and ``PyYAML>=6``,
    ``pillow`` and ``Pillow``); passing them all to pip is noisy and can
    conflict, so they are merged by name.
    """
    merged: dict[str, set[str]] = {}
    for requirement in requirements:
        match = NAME_RE.match(requirement.strip())
        if not match:
            continue
        name, specifier = match.group(1), match.group(2).strip()
        if name.lower() in SKIP_NAMES:
            continue
        merged.setdefault(name, set())
        if specifier:
            for spec in specifier.split(","):
                if spec.strip():
                    merged[name].add(spec.strip())

    out: list[str] = []
    for name, specifiers in merged.items():
        out.append(name + ",".join(sorted(specifiers)))
    return sorted(out)


def missing_requirements(requirements: list[str]) -> list[str]:
    """Names of required distributions that are not installed.

    Importing ``paddleocr`` succeeds even when its pipeline dependencies are
    missing (construction is what fails), so presence is checked against
    installed distribution metadata instead.
    """
    from importlib.metadata import PackageNotFoundError, version

    missing: list[str] = []
    for requirement in requirements:
        match = NAME_RE.match(requirement)
        name = match.group(1) if match else requirement
        try:
            version(name)
        except (PackageNotFoundError, ValueError):
            missing.append(name)
    return missing


def all_requirements() -> list[str]:
    return merge_requirements(
        [*requirements_of("paddlepaddle"), *requirements_of("paddleocr"), *requirements_of("paddlex")]
    )


def main() -> int:
    parser = argparse.ArgumentParser(description="Install PaddleOCR without replacing OpenCV")
    parser.add_argument("--check", action="store_true", help="Report status only, install nothing")
    args = parser.parse_args()

    deps = all_requirements()
    missing = missing_requirements(deps)

    if missing:
        print(f"Missing {len(missing)} dependency(ies): {', '.join(missing)}")
        if args.check:
            print("Run without --check to install them.")
            return 1
        # Step 1: the three top-level distributions, no dependency resolution.
        to_install(*PACKAGES, "--no-deps")
        # Step 2: everything they actually need, minus the OpenCV swap.
        print(f"\nInstalling {len(deps)} dependency(ies), skipping: {', '.join(sorted(SKIP_NAMES))}")
        print("  " + " ".join(deps))
        to_install(*deps)
    else:
        print("All OCR dependencies are present.")

    if args.check:
        return 0

    # Step 3: build an engine - this is what actually fails when a dependency
    # is missing, and the first build downloads the recognition models.
    import cv2

    from services.ocr import build_paddleocr

    build_paddleocr()
    print(f"\nReady: PaddleOCR built, using cv2 {cv2.__version__} (opencv-python, untouched)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
