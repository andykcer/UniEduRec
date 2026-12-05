"""Phase 3: unified candidate pool + Natural / Type-balanced negative sampling.

Inputs (Phase 2, frozen):
  phase2/eligibility_video.parquet
  phase2/eligibility_problem.parquet
  phase2/popularity_video.parquet
  phase2/popularity_problem.parquet
  phase2/events_s0.parquet

Outputs (phase3/):
  candidate_pool.parquet
  samples_natural_valid.parquet
  samples_natural_test.parquet
  samples_balanced_valid.parquet
  samples_balanced_test.parquet
  stats_phase3.json
  manifest_phase3.json

Protocol:
  Filtered (primary): positive_eligible=True and is_repeat_target=False
  Full (secondary):   all test targets; ineligible positives count as miss
  Non-repeat main:    is_repeat_target=False (318,390 test targets)

Negative sampling:
  - 99 negatives per target.
  - Natural: type drawn from the candidate-pool type distribution; item uniform
    within type.
  - Balanced: 49 video + 50 problem per target; item uniform within type.
  - Per-target stable RNG seed; negatives sorted before writing (byte-reproducible).
  - Exclude user-consumed items before the target and the positive itself.
"""
from __future__ import annotations

import argparse
import collections
import hashlib
import json
import random
import sys
import time
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

from .parquet_utils import ParquetBatchWriter, git_commit, now_iso, sha256_file, write_json


CANDIDATE_POOL_SCHEMA = pa.schema([
    ("item_id", pa.string()),
    ("item_type", pa.int8()),          # 0 = video, 1 = problem
    ("train_count", pa.int64()),
])

SAMPLE_SCHEMA = pa.schema([
    ("user_id", pa.string()),
    ("split", pa.string()),
    ("target_pos", pa.int8()),
    ("event_idx", pa.int32()),
    ("target_type", pa.int8()),
    ("target_item", pa.string()),
    ("target_ts_key", pa.int64()),
    ("prev_type", pa.int8()),
    ("is_repeat_target", pa.bool_()),
    ("positive_eligible", pa.bool_()),
    ("n_neg", pa.int16()),
    ("neg_video_count", pa.int8()),
    ("neg_problem_count", pa.int8()),
    ("neg_items", pa.list_(pa.string())),
    ("neg_types", pa.list_(pa.int8())),
])


def stable_seed(seed: int, user_id: str, split: str, event_idx: int) -> int:
    h = hashlib.sha256(f"{seed}|{user_id}|{split}|{event_idx}".encode()).digest()
    return int.from_bytes(h[:8], "big")


def sample_items(rng: random.Random, pool_list: list[str], exclude: set[str], k: int) -> list[str]:
    """Sample k unique items uniformly from pool_list excluding exclude."""
    if k <= 0:
        return []
    chosen: set[str] = set()
    n = len(pool_list)
    if n - len(exclude) < k:
        raise ValueError(f"insufficient pool: n={n} exclude={len(exclude)} k={k}")
    while len(chosen) < k:
        need = k - len(chosen)
        batch = rng.sample(pool_list, min(need + 8, n))
        for x in batch:
            if x not in exclude and x not in chosen:
                chosen.add(x)
                if len(chosen) == k:
                    break
    return sorted(chosen)


def _combine(neg_v: list[str], neg_p: list[str]) -> tuple[list[str], list[int]]:
    pairs = [(0, x) for x in neg_v] + [(1, x) for x in neg_p]
    pairs.sort(key=lambda t: (t[0], t[1]))
    return [x for _, x in pairs], [t for t, _ in pairs]


def _load_pool(path_v: Path, path_p: Path):
    tv = pq.read_table(path_v, columns=["item_id", "train_count"])
    tp = pq.read_table(path_p, columns=["item_id", "train_count"])
    v_items = [(x, int(c)) for x, c in zip(tv.column("item_id").to_pylist(),
                                           tv.column("train_count").to_pylist())]
    p_items = [(x, int(c)) for x, c in zip(tp.column("item_id").to_pylist(),
                                           tp.column("train_count").to_pylist())]
    return v_items, p_items


def run_phase3(root: Path, seed: int = 2026, n_neg: int = 99,
               out_dir: Path | None = None) -> dict:
    root = Path(root)
    p2 = root / "phase2"
    out_dir = Path(out_dir) if out_dir else root / "phase3"
    out_dir.mkdir(parents=True, exist_ok=True)

    t0 = time.time()
    # ---- candidate pool ----
    # eligibility files are the source of truth; candidate_pool is derived and separate.
    v_items, p_items = _load_pool(p2 / "eligibility_video.parquet",
                                  p2 / "eligibility_problem.parquet")
    pool_v_list = [x for x, _ in v_items]
    pool_p_list = [x for x, _ in p_items]
    pool_v_set = set(pool_v_list)
    pool_p_set = set(pool_p_list)
    pool_ratio_v = len(pool_v_list) / (len(pool_v_list) + len(pool_p_list))

    with ParquetBatchWriter(out_dir / "candidate_pool.parquet",
                            CANDIDATE_POOL_SCHEMA, 200_000) as w:
        for x, c in v_items:
            w.add((x, 0, c))
        for x, c in p_items:
            w.add((x, 1, c))
    print(f"[phase3] pool video={len(pool_v_list):,} problem={len(pool_p_list):,} "
          f"video_ratio={pool_ratio_v:.4f}", flush=True)

    # ---- sample writers ----
    writers = {
        ("natural", "valid"): ParquetBatchWriter(out_dir / "samples_natural_valid.parquet",
                                                 SAMPLE_SCHEMA, 10_000),
        ("natural", "test"): ParquetBatchWriter(out_dir / "samples_natural_test.parquet",
                                                SAMPLE_SCHEMA, 10_000),
        ("balanced", "valid"): ParquetBatchWriter(out_dir / "samples_balanced_valid.parquet",
                                                  SAMPLE_SCHEMA, 10_000),
        ("balanced", "test"): ParquetBatchWriter(out_dir / "samples_balanced_test.parquet",
                                                 SAMPLE_SCHEMA, 10_000),
    }

    stats = {
        "config": {"root": str(root), "out_dir": str(out_dir), "seed": seed,
                   "n_neg": n_neg, "protocols": ["natural", "balanced"]},
        "candidate_pool": {
            "video": len(pool_v_list), "problem": len(pool_p_list),
            "total": len(pool_v_list) + len(pool_p_list),
            "video_ratio": pool_ratio_v,
        },
        "samples": {},
        "conflicts": collections.Counter(),
        "elapsed_seconds": None,
        "notes": [
            "Filtered: positive_eligible=True and is_repeat_target=False.",
            "Full: all test targets; ineligible positives count as miss.",
            "Natural: type distribution follows candidate-pool ratio; item uniform within type.",
            "Balanced: 49 video + 50 problem per target; item uniform within type.",
            "Negative sampling is without replacement; positives and consumed items are excluded.",
            "This is sampled 1:99 ranking, not full-catalog ranking.",
        ],
    }
    for key in [("natural", "valid"), ("natural", "test"),
                ("balanced", "valid"), ("balanced", "test")]:
        stats["samples"][f"{key[0]}_{key[1]}"] = {
            "targets": 0, "non_repeat": 0, "filtered_eligible": 0,
            "positive_ineligible": 0, "repeat": 0,
            "neg_video_total": 0, "neg_problem_total": 0,
            "n_neg_hist": collections.Counter(),
            "cold_start_targets": 0,
        }

    # ---- stream events_s0, maintain consumed sets per user ----
    pf = pq.ParquetFile(p2 / "events_s0.parquet")
    cols = ["user_id", "event_idx", "split", "target_pos", "event_type",
            "item_id", "ts_key"]
    cur_uid = None
    consumed_v: set[str] = set()
    consumed_p: set[str] = set()
    prev_type = None
    batch_i = 0

    print("[phase3] sampling negatives ...", flush=True)
    for batch in pf.iter_batches(batch_size=200_000, columns=cols):
        batch_i += 1
        d = batch.to_pydict()
        for i in range(len(d["user_id"])):
            uid = d["user_id"][i]
            if uid != cur_uid:
                cur_uid = uid
                consumed_v = set()
                consumed_p = set()
                prev_type = None
            split = d["split"][i]
            typ = int(d["event_type"][i])
            item = d["item_id"][i]
            if split in ("valid", "test"):
                is_repeat = item in (consumed_v if typ == 0 else consumed_p)
                eligible = item in (pool_v_set if typ == 0 else pool_p_set)
                pos = int(d["target_pos"][i])
                ts = int(d["ts_key"][i])

                # excludes: consumed history before the target + the positive itself
                ex_v = consumed_v | ({item} if typ == 0 else set())
                ex_p = consumed_p | ({item} if typ == 1 else set())

                for protocol in ("natural", "balanced"):
                    rng = random.Random(stable_seed(seed, uid, split, int(d["event_idx"][i])))
                    if protocol == "natural":
                        k_v = sum(1 for _ in range(n_neg) if rng.random() < pool_ratio_v)
                        k_p = n_neg - k_v
                    else:
                        k_v = n_neg // 2
                        k_p = n_neg - k_v
                    neg_v = sample_items(rng, pool_v_list, ex_v, k_v)
                    neg_p = sample_items(rng, pool_p_list, ex_p, k_p)
                    neg_items, neg_types = _combine(neg_v, neg_p)

                    # conflict checks by construction
                    if item in neg_items and typ == 0 and item in neg_v:
                        stats["conflicts"]["positive_in_negatives"] += 1
                    if item in neg_items and typ == 1 and item in neg_p:
                        stats["conflicts"]["positive_in_negatives"] += 1
                    if len(set(neg_items)) != len(neg_items):
                        stats["conflicts"]["duplicate_negatives"] += 1
                    if any(x in (consumed_v if t == 0 else consumed_p) for x, t in zip(neg_items, neg_types)):
                        stats["conflicts"]["consumed_in_negatives"] += 1
                    if any(x not in (pool_v_set if t == 0 else pool_p_set) for x, t in zip(neg_items, neg_types)):
                        stats["conflicts"]["out_of_pool"] += 1

                    key = f"{protocol}_{split}"
                    s = stats["samples"][key]
                    s["targets"] += 1
                    if is_repeat:
                        s["repeat"] += 1
                    else:
                        s["non_repeat"] += 1
                    if eligible:
                        if not is_repeat:
                            s["filtered_eligible"] += 1
                    else:
                        s["positive_ineligible"] += 1
                        s["cold_start_targets"] += 1
                    s["neg_video_total"] += len(neg_v)
                    s["neg_problem_total"] += len(neg_p)
                    s["n_neg_hist"][len(neg_items)] += 1

                    writers[(protocol, split)].add((
                        uid, split, pos, int(d["event_idx"][i]), typ, item, ts,
                        prev_type, is_repeat, eligible, len(neg_items),
                        len(neg_v), len(neg_p), neg_items, neg_types,
                    ))

            # update consumed after the event (target or not)
            if typ == 0:
                consumed_v.add(item)
            else:
                consumed_p.add(item)
            prev_type = typ

        if batch_i % 50 == 0:
            print(f"[phase3] batches={batch_i} targets={sum(v['targets'] for v in stats['samples'].values())} "
                  f"elapsed={time.time()-t0:.0f}s", flush=True)

    for w in writers.values():
        w.close()

    for k in stats["samples"]:
        stats["samples"][k]["n_neg_hist"] = dict(stats["samples"][k]["n_neg_hist"])
    stats["conflicts"] = dict(stats["conflicts"])
    stats["elapsed_seconds"] = round(time.time() - t0, 1)
    write_json(out_dir / "stats_phase3.json", stats)

    manifest = {
        "generated_at": now_iso(),
        "git_commit": git_commit(Path(__file__).resolve().parents[2]),
        "config": stats["config"],
        "inputs": {},
        "outputs": {},
        "notes": stats["notes"],
    }
    for name in ("eligibility_video.parquet", "eligibility_problem.parquet",
                 "popularity_video.parquet", "popularity_problem.parquet",
                 "events_s0.parquet", "targets.parquet"):
        p = p2 / name
        h, size = sha256_file(p)
        manifest["inputs"][name] = {"size": size, "sha256": h}
    for p in sorted(out_dir.glob("*")):
        if p.is_file():
            manifest["outputs"][p.name] = p.stat().st_size
    write_json(out_dir / "manifest_phase3.json", manifest)

    print("[phase3] done", flush=True)
    return stats


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=r"data/processed/v3")
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--n-neg", type=int, default=99)
    ap.add_argument("--out-dir", default=None)
    args = ap.parse_args()
    run_phase3(Path(args.root), args.seed, args.n_neg,
               Path(args.out_dir) if args.out_dir else None)
