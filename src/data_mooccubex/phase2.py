"""Phase 2: cohort, Leave-Last-10 split, targets, training-sample popularity/eligibility.

Reads the Phase 1 event tables only. One streaming pass over problem_events
(grouped by user) merged with an in-memory video-event index.

U7 option B:
  - popularity / eligibility use events[:-10] for every user (training samples);
  - each user's validation/test targets are excluded;
  - this is a user-level offline protocol, not a strict global causal split.
"""
from __future__ import annotations

import collections
import json
import time
from dataclasses import dataclass, field
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

from .parquet_utils import ParquetBatchWriter, sha256_file, git_commit, now_iso, write_json


EVENT_SCHEMA = pa.schema([
    ("user_id", pa.string()),
    ("event_idx", pa.int32()),
    ("split", pa.string()),
    ("target_pos", pa.int8()),
    ("event_type", pa.int8()),
    ("item_id", pa.string()),
    ("ts_key", pa.int64()),
    ("watched_union_s", pa.float32()),
    ("is_correct", pa.int8()),
    ("attempts", pa.int16()),
    ("score", pa.float32()),
    ("exercise_id", pa.string()),
    ("course_id", pa.string()),
])

TARGET_SCHEMA = pa.schema([
    ("user_id", pa.string()),
    ("split", pa.string()),
    ("target_pos", pa.int8()),
    ("event_idx", pa.int32()),
    ("target_type", pa.int8()),
    ("target_item", pa.string()),
    ("target_ts_key", pa.int64()),
    ("prev_type", pa.int8()),
    ("prev_item", pa.string()),
    ("is_repeat_target", pa.bool_()),
])

COHORT_SCHEMA = pa.schema([
    ("user_id", pa.string()),
    ("n_video", pa.int32()),
    ("n_problem", pa.int32()),
    ("n_events", pa.int32()),
    ("is_s0", pa.bool_()),
])

POP_SCHEMA = pa.schema([
    ("item_id", pa.string()),
    ("train_count", pa.int64()),
])

ELIG_SCHEMA = pa.schema([
    ("item_id", pa.string()),
    ("train_count", pa.int64()),
    ("eligible_k1", pa.bool_()),
    ("eligible_k3", pa.bool_()),
    ("eligible_k5", pa.bool_()),
    ("eligible_k10", pa.bool_()),
    ("eligible_k20", pa.bool_()),
])


@dataclass
class Phase2State:
    pop_video: collections.Counter = field(default_factory=collections.Counter)
    pop_problem: collections.Counter = field(default_factory=collections.Counter)
    s0_users: int = 0
    users: int = 0
    valid_targets: int = 0
    test_targets: int = 0
    repeat_valid: int = 0
    repeat_test: int = 0
    prev_type: collections.Counter = field(default_factory=collections.Counter)
    split_events: collections.Counter = field(default_factory=collections.Counter)
    s0_events: int = 0
    # test target coverage counters
    test_items_all_video: collections.Counter = field(default_factory=collections.Counter)
    test_items_all_problem: collections.Counter = field(default_factory=collections.Counter)
    test_items_main_video: collections.Counter = field(default_factory=collections.Counter)
    test_items_main_problem: collections.Counter = field(default_factory=collections.Counter)
    max_user_events: int = 0


def load_video_by_user(path: Path) -> dict[str, list[tuple]]:
    """user_id -> list of (ts_key, 0, item_id, watched_union, course_id)."""
    table = pq.read_table(path, columns=["user_id", "ccid", "video_id", "ts_key",
                                         "watched_union_s", "course_id"])
    d = collections.defaultdict(list)
    for uid, ccid, vid, ts, watched, course in zip(
        table.column("user_id").to_pylist(),
        table.column("ccid").to_pylist(),
        table.column("video_id").to_pylist(),
        table.column("ts_key").to_pylist(),
        table.column("watched_union_s").to_pylist(),
        table.column("course_id").to_pylist(),
    ):
        item = ccid if ccid else vid
        d[uid].append((ts, 0, item, watched, course))
    return d


def _process_user(uid: str, prows: list[tuple], vevents: list[tuple],
                  state: Phase2State, writers: dict) -> None:
    events = list(vevents) + prows
    if not events:
        return
    events.sort(key=lambda e: (e[0], e[1], e[2]))
    n_video = len(vevents)
    n_problem = len(prows)
    n = len(events)
    state.users += 1
    state.max_user_events = max(state.max_user_events, n)

    # U7-B: training samples = all but the last 10 merged events
    train = events[:-10] if n > 10 else []
    for e in train:
        if e[1] == 0:
            state.pop_video[e[2]] += 1
        else:
            state.pop_problem[e[2]] += 1

    is_s0 = n_video >= 5 and n_problem >= 10
    writers["cohort"].add((uid, n_video, n_problem, n, is_s0))
    if not is_s0:
        return

    state.s0_users += 1
    state.s0_events += n
    seen_v: set[str] = set()
    seen_p: set[str] = set()

    for idx, e in enumerate(events):
        ts, typ, item = e[0], e[1], e[2]
        if idx < n - 10:
            split, pos = "train", 0
        elif idx < n - 5:
            split, pos = "valid", idx - (n - 10) + 1
        else:
            split, pos = "test", idx - (n - 5) + 1
        state.split_events[split] += 1

        if typ == 0:
            _, _, _, watched, course = e
            is_correct = attempts = score = exercise = None
        else:
            _, _, _, is_correct, attempts, score, exercise, course = e
            watched = None

        writers["events"].add((uid, idx, split, pos, typ, item, ts,
                               watched, is_correct, attempts, score, exercise, course))

        if idx >= n - 10:
            prev_type = events[idx - 1][1] if idx > 0 else None
            prev_item = events[idx - 1][2] if idx > 0 else None
            is_repeat = item in (seen_v if typ == 0 else seen_p)
            writers["targets"].add((uid, split, pos, idx, typ, item, ts,
                                    prev_type, prev_item, is_repeat))
            state.prev_type[prev_type] += 1
            if split == "valid":
                state.valid_targets += 1
                if is_repeat:
                    state.repeat_valid += 1
            else:
                state.test_targets += 1
                if is_repeat:
                    state.repeat_test += 1
                if typ == 0:
                    state.test_items_all_video[item] += 1
                    if not is_repeat:
                        state.test_items_main_video[item] += 1
                else:
                    state.test_items_all_problem[item] += 1
                    if not is_repeat:
                        state.test_items_main_problem[item] += 1

        if typ == 0:
            seen_v.add(item)
        else:
            seen_p.add(item)


def _write_popularity(path: Path, counter: collections.Counter, schema) -> None:
    with ParquetBatchWriter(path, schema, batch_rows=200_000) as w:
        for item in sorted(counter):
            w.add((item, int(counter[item])))


def _write_eligibility(path: Path, counter: collections.Counter, schema) -> None:
    with ParquetBatchWriter(path, schema, batch_rows=200_000) as w:
        for item in sorted(counter):
            c = int(counter[item])
            w.add((item, c, c >= 1, c >= 3, c >= 5, c >= 10, c >= 20))


def _coverage(items: collections.Counter, pop: collections.Counter,
              ks=(1, 3, 5, 10, 20)) -> dict:
    total = sum(items.values())
    out = {"targets": total}
    for k in ks:
        hit = sum(c for item, c in items.items() if pop.get(item, 0) >= k)
        out[f"k{k}"] = (hit / total) if total else None
        out[f"k{k}_hit"] = hit
    return out


def run_phase2(root: Path, out_dir: Path | None = None) -> dict:
    root = Path(root)
    out_dir = Path(out_dir) if out_dir else root / "phase2"
    out_dir.mkdir(parents=True, exist_ok=True)

    video_path = root / "video_events.parquet"
    problem_path = root / "problem_events.parquet"

    t0 = time.time()
    print("[phase2] loading video events ...", flush=True)
    video_by_user = load_video_by_user(video_path)
    print(f"[phase2] video users={len(video_by_user):,}", flush=True)

    state = Phase2State()
    writers = {
        "events": ParquetBatchWriter(out_dir / "events_s0.parquet", EVENT_SCHEMA, 200_000),
        "targets": ParquetBatchWriter(out_dir / "targets.parquet", TARGET_SCHEMA, 200_000),
        "cohort": ParquetBatchWriter(out_dir / "cohort.parquet", COHORT_SCHEMA, 200_000),
    }

    pf = pq.ParquetFile(problem_path)
    cols = ["user_id", "problem_id", "submit_key", "is_correct", "attempts",
            "score", "exercise_id", "course_id"]
    cur_uid = None
    cur_rows: list[tuple] = []
    seen_problem_users: set[str] = set()

    print("[phase2] streaming problem events ...", flush=True)
    batch_i = 0
    for batch in pf.iter_batches(batch_size=200_000, columns=cols):
        batch_i += 1
        d = batch.to_pydict()
        n_batch = len(d["user_id"])
        for i in range(n_batch):
            uid = d["user_id"][i]
            if uid != cur_uid:
                if cur_uid is not None:
                    _process_user(cur_uid, cur_rows, video_by_user.get(cur_uid, []), state, writers)
                    cur_rows = []
                cur_uid = uid
                seen_problem_users.add(uid)
            cur_rows.append((
                d["submit_key"][i], 1, str(d["problem_id"][i]),
                d["is_correct"][i], d["attempts"][i], d["score"][i],
                d["exercise_id"][i], d["course_id"][i],
            ))
        if batch_i % 50 == 0:
            print(f"[phase2] batches={batch_i} users={state.users:,} "
                  f"elapsed={time.time()-t0:.0f}s", flush=True)

    if cur_uid is not None:
        _process_user(cur_uid, cur_rows, video_by_user.get(cur_uid, []), state, writers)

    # video-only users (no problem rows) still contribute training popularity
    print("[phase2] processing video-only users ...", flush=True)
    for uid, vevents in video_by_user.items():
        if uid not in seen_problem_users:
            _process_user(uid, [], vevents, state, writers)

    for w in writers.values():
        w.close()

    print("[phase2] writing popularity / eligibility ...", flush=True)
    _write_popularity(out_dir / "popularity_video.parquet", state.pop_video, POP_SCHEMA)
    _write_popularity(out_dir / "popularity_problem.parquet", state.pop_problem, POP_SCHEMA)
    _write_eligibility(out_dir / "eligibility_video.parquet", state.pop_video, ELIG_SCHEMA)
    _write_eligibility(out_dir / "eligibility_problem.parquet", state.pop_problem, ELIG_SCHEMA)

    def pool(counter, k):
        return sum(1 for v in counter.values() if v >= k)

    stats = {
        "generated_at": now_iso(),
        "config": {
            "root": str(root),
            "out_dir": str(out_dir),
            "cohort": {"video_min": 5, "problem_min": 10},
            "split": "leave-last-10: last 5 test, previous 5 validation",
            "eligibility": "U7-B training samples = all but last 10 merged events per user",
        },
        "users": state.users,
        "s0_users": state.s0_users,
        "s0_events": state.s0_events,
        "max_user_events": state.max_user_events,
        "split_events": dict(state.split_events),
        "targets": {
            "valid": state.valid_targets,
            "test": state.test_targets,
            "repeat_valid": state.repeat_valid,
            "repeat_test": state.repeat_test,
            "main_test": state.test_targets - state.repeat_test,
        },
        "prev_type": {str(k): v for k, v in state.prev_type.items()},
        "popularity": {
            "video_items": len(state.pop_video),
            "problem_items": len(state.pop_problem),
            "pools": {str(k): {"video": pool(state.pop_video, k),
                                "problem": pool(state.pop_problem, k)}
                      for k in (1, 3, 5, 10, 20)},
        },
        "test_positive_coverage": {
            "all": {
                "video": _coverage(state.test_items_all_video, state.pop_video),
                "problem": _coverage(state.test_items_all_problem, state.pop_problem),
            },
            "main_excluding_repeats": {
                "video": _coverage(state.test_items_main_video, state.pop_video),
                "problem": _coverage(state.test_items_main_problem, state.pop_problem),
            },
        },
        "elapsed_seconds": round(time.time() - t0, 1),
        "notes": [
            "Popularity/eligibility use training samples only (all events except each user's last 10).",
            "This is a user-level offline protocol; cross-user time alignment is not strict.",
            "events_s0 excludes less-active users; popularity is global over all users.",
            "Main test targets exclude repeat targets; repeat flags are in targets.parquet.",
        ],
    }
    write_json(out_dir / "stats_phase2.json", stats)

    manifest = {
        "generated_at": now_iso(),
        "git_commit": git_commit(Path(__file__).resolve().parents[2]),
        "inputs": {},
        "outputs": {},
        "config": stats["config"],
    }
    for p in (video_path, problem_path):
        h, size = sha256_file(p)
        manifest["inputs"][p.name] = {"size": size, "sha256": h}
    for p in sorted(out_dir.glob("*")):
        if p.is_file():
            manifest["outputs"][p.name] = p.stat().st_size
    write_json(out_dir / "manifest_phase2.json", manifest)

    print(f"[phase2] done: {json.dumps(stats, ensure_ascii=False)[:1200]}", flush=True)
    return stats


if __name__ == "__main__":
    import argparse
    import sys

    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=r"data/processed/v3")
    ap.add_argument("--out-dir", default=None)
    args = ap.parse_args()
    run_phase2(Path(args.root), Path(args.out_dir) if args.out_dir else None)
