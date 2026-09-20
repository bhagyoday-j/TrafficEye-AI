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


def pip(*args: str) -> None:
    cmd = [sys.executable, "-m", "pip", *args]
    print("$ " + " ".join(cmd))
    subprocess.run(cmd, check=False)


def to_install(*packages: str, check: bool = False) -> None:
    cmd = ["install", "--no-input"]
    if check:
        cmd.append("--dry-run")
    pip(*cmd, *packages)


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


def engine_status() -> dict:
    """Ask the OCR stage whether it can actually run.

    Distribution names are not sufficient: ``install_ocr.py`` deliberately skips
    ``opencv-contrib-python`` (see :data:`SKIP_NAMES`), but PaddleX resolves its
    extras through distribution *metadata*, so the engine still refuses to build.
    Reporting only the dependency list therefore printed a clean bill of health
    for a stack that could not read a single plate.
    """
    from services.ocr import PlateOCR

    return PlateOCR(engine="paddleocr").availability()


#: Rendered onto a synthetic plate by :func:`sample_plate` and read back, so the
#: installer proves the engine works rather than merely loading.
SAMPLE_PLATE = "MH17AB1234"


def sample_plate():
    """A synthetic Indian plate image, sized so no character is clipped."""
    import cv2
    import numpy as np

    (text_w, text_h), baseline = cv2.getTextSize(SAMPLE_PLATE, cv2.FONT_HERSHEY_SIMPLEX, 1.6, 3)
    width, height = text_w + 40, text_h + baseline + 40
    image = np.full((height, width, 3), 245, np.uint8)
    cv2.rectangle(image, (2, 2), (width - 3, height - 3), (20, 20, 20), 3)
    cv2.putText(
        image, SAMPLE_PLATE, (20, height - 20 - baseline), cv2.FONT_HERSHEY_SIMPLEX, 1.6, (15, 15, 15), 3, cv2.LINE_AA
    )
    return image


def read_test() -> tuple[bool, str]:
    """Read :func:`sample_plate` with the real engine and report the outcome.

    Constructing the reader is not proof that a plate can be read: PaddlePaddle
    3.x builds happily and then raises from its oneDNN path on every ``predict``,
    so every case ends up rejected with "plate not recognised".  Only an actual
    read distinguishes a working install from one that merely imports.
    """
    from services.ocr import PlateOCR

    try:
        result = PlateOCR(engine="paddleocr").read(sample_plate())
    except Exception as exc:  # noqa: BLE001 - report the real reason, not a traceback
        return False, f"the engine raised: {exc}"

    if result.text == SAMPLE_PLATE:
        return True, f"read {result.text!r} at {result.confidence:.2f} confidence"
    return False, (
        f"read {result.raw_text!r} instead of {SAMPLE_PLATE!r} "
        "(the engine runs, but its output is wrong)"
    )


def main() -> int:
    parser = argparse.ArgumentParser(description="Install PaddleOCR without replacing OpenCV")
    parser.add_argument("--check", action="store_true", help="Report status only, install nothing")
    parser.add_argument(
        "--with-opencv-contrib",
        action="store_true",
        help="Also replace opencv-python with opencv-contrib-python, which PaddleX requires",
    )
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

    if args.with_opencv_contrib:
        # PaddleX enables the OCR pipeline only when ``opencv-contrib-python``
        # resolves by name. It provides the same ``cv2`` module as the installed
        # ``opencv-python``, so the two are interchangeable at runtime - but pip
        # must rewrite cv2/cv2.pyd, which fails while any process (a running
        # uvicorn, an open notebook) has cv2 loaded. Hence the explicit flag, and
        # hence doing it in two steps so pip does not have to resolve a conflict
        # between two distributions that both own cv2.
        print("\nReplacing opencv-python with opencv-contrib-python ...")
        print("  Stop any running server or notebook that has imported cv2 first.")
        pip("uninstall", "-y", "opencv-python")
        pip("install", "--no-input", "opencv-contrib-python")

    status = engine_status()
    if args.check:
        if missing:
            return 1
        if not status["available"]:
            print(f"\nBUT {status['engine']} still cannot start:\n  {status['hint']}")
            if not args.with_opencv_contrib:
                print("\nIf the blocker is opencv-contrib-python, re-run with --with-opencv-contrib.")
            return 1
        print(f"\n{status['engine']} is ready.")
        print("This checks that the engine *loads*; run without --check to also read a test plate.")
        return 0

    # Build the engine: this is what actually fails when a dependency is missing,
    # and the first build downloads the recognition models.
    import cv2

    try:
        from services.ocr import build_paddleocr

        build_paddleocr()
    except Exception as exc:  # noqa: BLE001 - report the real reason, not a traceback
        print(f"\nPaddleOCR still cannot start: {exc}")
        print(f"  engine status: {status['hint']}")
        return 1

    # ...and prove it with a real read, because building it proves nothing.
    ok, detail = read_test()
    if not ok:
        print(f"\nPaddleOCR built but cannot read a plate: {detail}")
        return 1

    print(f"\nReady: PaddleOCR {detail}, using cv2 {cv2.__version__}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
