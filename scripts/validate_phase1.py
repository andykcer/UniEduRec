"""Validate Phase 1 outputs against the audited expectations.

Read-only. Usage:
    python scripts/validate_phase1.py --root data/processed/v3
"""
from __future__ import annotations

import argparse
import datetime
import json
import sys
from pathlib import Path

import pyarrow.parquet as pq

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

EXPECTED = {
    "catalog_course": 3_781,
    "catalog_problem": 2_454_422,
    "catalog_video": 2_801_289,
    "catalog_exercise": 384_316,
    "video_events": 1_635_401,
    "problem_events": 133_384_333,
}


def check_sorted(name: str, path: Path, uid_col: str, key_col: str, limit: int | None = None):
    pf = pq.ParquetFile(path)
    bad = 0
    seen = 0
    prev_u = prev_k = None
    for batch in pf.iter_batches(batch_size=200_000, columns=[uid_col, key_col]):
        uids = batch.column(0).to_pylist()
        keys = batch.column(1).to_pylist()
        for u, k in zip(uids, keys):
            if u == prev_u and k is not None and prev_k is not None and k < prev_k:
                bad += 1
            prev_u, prev_k = u, k
            seen += 1
            if limit is not None and seen >= limit:
                return bad
    return bad


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=r"data/processed/v3")
    args = ap.parse_args()
    root = Path(args.root)
    ok = True

    print(f"root={root}")
    for name, expected in EXPECTED.items():
        path = root / f"{name}.parquet"
        if not path.exists():
            print(f"[FAIL] {name}: missing")
            ok = False
            continue
        actual = pq.ParquetFile(path).metadata.num_rows
        status = "OK" if actual == expected else "MISMATCH"
        print(f"[{status}] {name}: rows={actual:,} expected={expected:,} size={path.stat().st_size:,}")
        if actual != expected:
            ok = False

    # schema checks
    v_schema = pq.ParquetFile(root / "video_events.parquet").schema_arrow
    p_schema = pq.ParquetFile(root / "problem_events.parquet").schema_arrow
    print("video schema:", v_schema)
    print("problem schema:", p_schema)
    for col in ["user_id", "video_id", "ccid", "ts_raw_epoch", "ts_utc8", "ts_key",
                "watched_union_s", "watched_sum_s", "n_segments"]:
        if col not in v_schema.names:
            print(f"[FAIL] video missing column {col}")
            ok = False
    for col in ["user_id", "problem_id", "submit_time", "submit_key", "is_correct",
                "attempts", "score", "exercise_id", "course_id"]:
        if col not in p_schema.names:
            print(f"[FAIL] problem missing column {col}")
            ok = False

    # sorting
    v_bad = check_sorted("video_events", root / "video_events.parquet", "user_id", "ts_key")
    p_bad = check_sorted("problem_events", root / "problem_events.parquet", "user_id", "submit_key",
                         limit=2_000_000)
    print(f"video within-user sort violations={v_bad}; problem (first 2M)={p_bad}")
    if v_bad or p_bad:
        ok = False

    # UTC+8 sample
    row = pq.read_table(root / "video_events.parquet",
                        columns=["ts_raw_epoch", "ts_utc8"]).slice(0, 1).to_pylist()[0]
    expected = datetime.datetime.utcfromtimestamp(row["ts_raw_epoch"] + 8 * 3600).strftime("%Y-%m-%d %H:%M:%S")
    print(f"UTC+8 sample: {row['ts_utc8']} expected {expected}")
    if row["ts_utc8"] != expected:
        print("[FAIL] UTC+8 mismatch")
        ok = False

    # attempts sanity (compute min/max without materializing all values)
    import pyarrow.compute as pc
    att = pq.read_table(root / "problem_events.parquet", columns=["attempts"]).column("attempts")
    print(f"attempts min={pc.min(att).as_py()} max={pc.max(att).as_py()}")

    # stats/manifest
    for name in ("stats.json", "manifest.json"):
        path = root / name
        if not path.exists():
            print(f"[FAIL] {name} missing")
            ok = False
        else:
            print(f"[OK] {name} size={path.stat().st_size}")

    print("RESULT:", "PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
