"""Lightweight MOOCCubeX data readiness check.

Checks zip members and external event files without loading large JSON into memory.
Usage:
    python scripts/check_dataset.py --raw-root data/MOOCCubeX
"""
from __future__ import annotations

import argparse
import sys
import zipfile
from pathlib import Path

REQUIRED_ZIP = [
    "MOOCCubeX/entities/course.json",
    "MOOCCubeX/entities/video.json",
    "MOOCCubeX/entities/problem.json",
    "MOOCCubeX/relations/video_id-ccid.txt",
]
OPTIONAL_ZIP = [
    "MOOCCubeX/relations/exercise-problem.txt",
    "MOOCCubeX/entities/concept.json",
    "MOOCCubeX/relations/concept-video.txt",
    "MOOCCubeX/relations/concept-problem.txt",
    "MOOCCubeX/relations/course-field.json",
]
REQUIRED_EXTERNAL = [
    "relations/user-video.json",
    "relations/user-problem.json",
]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw-root", default="data/MOOCCubeX")
    args = ap.parse_args()
    root = Path(args.raw_root)
    print(f"raw_root: {root.resolve()}")
    if not root.exists():
        print("ERROR: raw root does not exist", file=sys.stderr)
        return 2

    missing = []
    zip_path = root / "MOOCCubeX.zip"
    if not zip_path.exists():
        print("ERROR: missing MOOCCubeX.zip (Phase 1 reads catalog entities from this archive)")
        missing.append(str(zip_path))
    else:
        print(f"OK: {zip_path.name} ({zip_path.stat().st_size:,} bytes)")
        with zipfile.ZipFile(zip_path) as zf:
            names = set(zf.namelist())
            for name in REQUIRED_ZIP:
                if name not in names:
                    print(f"ERROR: missing zip member: {name}", file=sys.stderr)
                    missing.append(name)
                else:
                    print(f"OK: zip member {name}")
            for name in OPTIONAL_ZIP:
                print(("OK: optional " if name in names else "INFO: optional missing ") + name)

    for name in REQUIRED_EXTERNAL:
        p = root / name
        if not p.exists():
            print(f"ERROR: missing external raw file: {p}", file=sys.stderr)
            missing.append(str(p))
        elif p.stat().st_size == 0:
            print(f"ERROR: empty raw file: {p}", file=sys.stderr)
            missing.append(str(p))
        else:
            print(f"OK: external {name} ({p.stat().st_size:,} bytes)")

    if missing:
        print(f"\nFAIL: {len(missing)} required item(s) missing.", file=sys.stderr)
        return 1
    print("\nPASS: required MOOCCubeX inputs are present. Processed data is not checked here.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
