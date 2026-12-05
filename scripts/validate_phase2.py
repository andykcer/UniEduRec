"""Validate Phase 2 outputs (cohort, split, popularity, eligibility).

Read-only. Usage:
    python scripts/validate_phase2.py --root data/processed/v3
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pyarrow.parquet as pq

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

EXPECTED_S0 = 64_062
EXPECTED_TARGETS_PER_SPLIT = EXPECTED_S0 * 5  # 320,310


def rows(path: Path) -> int:
    return pq.ParquetFile(path).metadata.num_rows


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=r"data/processed/v3")
    args = ap.parse_args()
    p2 = Path(args.root) / "phase2"
    ok = True

    stats_path = p2 / "stats_phase2.json"
    if not stats_path.exists():
        print(f"[FAIL] missing {stats_path}")
        return 1
    stats = json.loads(stats_path.read_text(encoding="utf-8"))

    checks = []
    def check(label, actual, expected):
        nonlocal ok
        good = actual == expected
        checks.append((label, actual, expected, good))
        if not good:
            ok = False

    check("s0_users", stats["s0_users"], EXPECTED_S0)
    check("valid targets", stats["targets"]["valid"], EXPECTED_TARGETS_PER_SPLIT)
    check("test targets", stats["targets"]["test"], EXPECTED_TARGETS_PER_SPLIT)
    check("cohort rows", rows(p2 / "cohort.parquet"), stats["users"])
    check("events_s0 rows", rows(p2 / "events_s0.parquet"), stats["s0_events"])
    check("targets rows", rows(p2 / "targets.parquet"),
          stats["targets"]["valid"] + stats["targets"]["test"])
    check("split total", sum(stats["split_events"].values()), stats["s0_events"])
    check("popularity_video rows", rows(p2 / "popularity_video.parquet"),
          stats["popularity"]["video_items"])
    check("popularity_problem rows", rows(p2 / "popularity_problem.parquet"),
          stats["popularity"]["problem_items"])
    check("eligibility_video rows", rows(p2 / "eligibility_video.parquet"),
          stats["popularity"]["video_items"])
    check("eligibility_problem rows", rows(p2 / "eligibility_problem.parquet"),
          stats["popularity"]["problem_items"])

    # pool sizes at k from stats
    for k in ("1", "3", "5", "10", "20"):
        v = stats["popularity"]["pools"][k]["video"]
        p = stats["popularity"]["pools"][k]["problem"]
        print(f"pool k={k}: video={v:,} problem={p:,}")

    # coverage
    cov = stats["test_positive_coverage"]["main_excluding_repeats"]
    print("main test coverage k1: video=%s problem=%s" % (cov["video"]["k1"], cov["problem"]["k1"]))
    if cov["video"]["k1"] is not None and cov["video"]["k1"] < 0.99:
        print("[WARN] video main-test coverage k=1 < 99%")
    if cov["problem"]["k1"] is not None and cov["problem"]["k1"] < 0.99:
        print("[WARN] problem main-test coverage k=1 < 99%")

    # schema and sample user consistency
    ev_schema = pq.ParquetFile(p2 / "events_s0.parquet").schema_arrow
    tg_schema = pq.ParquetFile(p2 / "targets.parquet").schema_arrow
    print("events schema:", ev_schema)
    print("targets schema:", tg_schema)

    sample = pq.read_table(p2 / "cohort.parquet",
                           columns=["user_id", "n_events", "is_s0"]).to_pylist()
    s0 = [r for r in sample if r["is_s0"]]
    print(f"cohort sample: total={len(sample):,} s0={len(s0):,}")
    check("cohort s0 count", len(s0), EXPECTED_S0)

    uid = s0[0]["user_id"] if s0 else None
    if uid:
        ev = pq.read_table(p2 / "events_s0.parquet",
                           filters=[("user_id", "=", uid)]).to_pylist()
        tg = pq.read_table(p2 / "targets.parquet",
                           filters=[("user_id", "=", uid)]).to_pylist()
        ev.sort(key=lambda r: r["event_idx"])
        n = len(ev)
        print(f"sample user {uid}: events={n} targets={len(tg)}")
        if n != s0[0]["n_events"]:
            print("[FAIL] sample user n_events mismatch")
            ok = False
        if [r["event_idx"] for r in ev] != list(range(n)):
            print("[FAIL] event_idx not contiguous")
            ok = False
        expected_splits = (
            ["train"] * max(0, n - 10)
            + ["valid"] * 5
            + ["test"] * 5
        )
        if [r["split"] for r in ev] != expected_splits:
            print("[FAIL] split labels mismatch")
            ok = False
        if len(tg) != 10:
            print("[FAIL] sample targets != 10")
            ok = False

    print("\n=== checks ===")
    for label, actual, expected, good in checks:
        print(f"[{'OK' if good else 'FAIL'}] {label}: {actual} (expected {expected})")
    print("RESULT:", "PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
