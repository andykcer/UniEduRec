"""Validate Phase 3 candidate pool and negative samples.

Read-only. Usage:
    python scripts/validate_phase3.py --root data/processed/v3
"""
from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

import pyarrow.parquet as pq

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

# import sampling helpers from the generator for reproducibility checks
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.data_mooccubex.phase3 import stable_seed, sample_items, _combine

EXPECTED_TEST = 320_310
EXPECTED_NON_REPEAT = 318_390
EXPECTED_FILTERED = 312_760


def rows(path: Path) -> int:
    return pq.ParquetFile(path).metadata.num_rows


def load_pool(root: Path):
    ev = pq.read_table(root / "phase2" / "eligibility_video.parquet", columns=["item_id"])
    ep = pq.read_table(root / "phase2" / "eligibility_problem.parquet", columns=["item_id"])
    v = ev.column("item_id").to_pylist()
    p = ep.column("item_id").to_pylist()
    return v, p


def recompute_for_row(row, events, pool_v, pool_p, ratio, seed, protocol, n_neg):
    uid = row["user_id"]
    typ = int(row["target_type"])
    item = row["target_item"]
    target_idx = int(row["event_idx"])
    consumed_v = set(); consumed_p = set()
    for e in events:
        if int(e["event_idx"]) >= target_idx:
            break
        if int(e["event_type"]) == 0:
            consumed_v.add(e["item_id"])
        else:
            consumed_p.add(e["item_id"])
    ex_v = consumed_v | ({item} if typ == 0 else set())
    ex_p = consumed_p | ({item} if typ == 1 else set())
    rng = random.Random(stable_seed(seed, uid, row["split"], target_idx))
    if protocol == "natural":
        k_v = sum(1 for _ in range(n_neg) if rng.random() < ratio)
        k_p = n_neg - k_v
    else:
        k_v = n_neg // 2
        k_p = n_neg - k_v
    neg_v = sample_items(rng, pool_v, ex_v, k_v)
    neg_p = sample_items(rng, pool_p, ex_p, k_p)
    items, types = _combine(neg_v, neg_p)
    return items, types, consumed_v, consumed_p


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=r"data/processed/v3")
    args = ap.parse_args()
    root = Path(args.root)
    p3 = root / "phase3"
    ok = True

    stats = json.loads((p3 / "stats_phase3.json").read_text(encoding="utf-8"))
    pool_v, pool_p = load_pool(root)
    seed = int(stats["config"]["seed"])
    n_neg = int(stats["config"]["n_neg"])
    ratio = len(pool_v) / (len(pool_v) + len(pool_p))

    def check(label, actual, expected, tol=0):
        nonlocal ok
        good = abs(actual - expected) <= tol if isinstance(expected, float) else actual == expected
        print(f"[{'OK' if good else 'FAIL'}] {label}: {actual} (expected {expected})")
        if not good:
            ok = False

    print(f"pool: video={len(pool_v):,} problem={len(pool_p):,} video_ratio={ratio:.5f}")
    check("candidate_pool rows", rows(p3 / "candidate_pool.parquet"), len(pool_v) + len(pool_p))
    check("pool video", stats["candidate_pool"]["video"], len(pool_v))
    check("pool problem", stats["candidate_pool"]["problem"], len(pool_p))

    files = ["samples_natural_valid", "samples_natural_test",
             "samples_balanced_valid", "samples_balanced_test"]
    for name in files:
        check(f"{name} rows", rows(p3 / f"{name}.parquet"), EXPECTED_TEST)
        s = stats["samples"][name.replace("samples_", "")]
        hist = s["n_neg_hist"]
        check(f"{name} n_neg=99", hist.get("99", 0), EXPECTED_TEST)

    for name in ("natural_test", "balanced_test"):
        s = stats["samples"][name]
        check(f"{name} non_repeat", s["non_repeat"], EXPECTED_NON_REPEAT)
        check(f"{name} filtered_eligible", s["filtered_eligible"], EXPECTED_FILTERED)
        check(f"{name} repeat", s["repeat"], 1_920)
        check(f"{name} positive_ineligible", s["positive_ineligible"], 5_731)
        tot = s["neg_video_total"] + s["neg_problem_total"]
        vr = s["neg_video_total"] / tot if tot else 0.0
        expected = ratio if name == "natural_test" else 49 / 99
        print(f"[{'OK' if abs(vr-expected)<0.01 else 'WARN'}] {name} neg video ratio={vr:.4f} (expected ~{expected:.4f})")
        if abs(vr - expected) >= 0.01:
            # natural can fluctuate slightly; require within 1 percentage point
            ok = False

    print("conflicts:", stats.get("conflicts"))
    for k, v in (stats.get("conflicts") or {}).items():
        check(f"conflict {k}", v, 0)

    # reproducibility + conflict checks on a small sample of test rows
    for protocol, fname in (("natural", "samples_natural_test"), ("balanced", "samples_balanced_test")):
        picks = []
        seen = set()
        pf = pq.ParquetFile(p3 / f"{fname}.parquet")
        for batch in pf.iter_batches(batch_size=2000):
            for r in batch.to_pylist():
                if r["user_id"] not in seen:
                    picks.append(r); seen.add(r["user_id"])
                if len(picks) >= 3:
                    break
            if len(picks) >= 3:
                break
        for r in picks:
            events = pq.read_table(root / "phase2" / "events_s0.parquet",
                                   filters=[("user_id", "=", r["user_id"])]).to_pylist()
            events.sort(key=lambda e: e["event_idx"])
            items, types, consumed_v, consumed_p = recompute_for_row(
                r, events, pool_v, pool_p, ratio, seed, protocol, n_neg)
            same_items = items == r["neg_items"]
            same_types = types == r["neg_types"]
            pos = r["target_item"]
            conflict = (pos in items) or any(
                (x in consumed_v if t == 0 else x in consumed_p)
                for x, t in zip(items, types)
            )
            print(f"[{'OK' if same_items and same_types and not conflict else 'FAIL'}] "
                  f"repro/conflict {protocol} user={r['user_id']} event_idx={r['event_idx']} "
                  f"repro={same_items and same_types} conflict={conflict}")
            if not (same_items and same_types and not conflict):
                ok = False

    print("RESULT:", "PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
