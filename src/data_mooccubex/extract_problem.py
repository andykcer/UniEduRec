"""Stream user-problem.json into per-user time-sorted problem events.

The source file is grouped by contiguous user blocks but is NOT sorted by
submit_time inside a user. We sort each user's rows before writing.
"""
from __future__ import annotations

import collections
import json
import time

import pyarrow as pa

from .catalog import CatalogBundle
from .config import Phase1Config
from .parquet_utils import ParquetBatchWriter

PROBLEM_EVENT_SCHEMA = pa.schema([
    ("user_id", pa.string()),
    ("problem_id", pa.int64()),
    ("submit_time", pa.string()),
    ("submit_key", pa.int64()),
    ("is_correct", pa.int8()),
    ("attempts", pa.int16()),
    ("score", pa.float32()),
    ("exercise_id", pa.string()),
    ("course_id", pa.string()),
])


def _tkey(b: bytes) -> int:
    return (int(b[0:4]) * 10**10 + int(b[5:7]) * 10**8 + int(b[8:10]) * 10**6
            + int(b[11:13]) * 10**4 + int(b[14:16]) * 10**2 + int(b[17:19]))


def _extract(line: bytes):
    """Fast offset extraction with a json fallback. Returns a tuple or None."""
    try:
        i = line.index(b'"user_id": "') + 12
        uid = line[i:line.index(b'"', i)].decode()
        j = line.index(b'"problem_id": "Pm_') + 18
        pid = int(line[j:line.index(b'"', j)])
        k = line.index(b'"submit_time": "') + 16
        t = line[k:k + 19]
        m = line.index(b'"is_correct": ') + 14
        corr = int(chr(line[m]))
        a = line.index(b'"attempts": ') + 12
        ae = line.index(b',', a)
        attempts = int(line[a:ae])
        s = line.index(b'"score": ') + 9
        if line[s:s + 4] == b"null":
            score = None
        else:
            se = line.index(b',', s)
            score = float(line[s:se])
        return uid, pid, t, corr, attempts, score
    except Exception:
        try:
            o = json.loads(line)
            t = o["submit_time"].encode()
            score = o.get("score")
            return (o["user_id"], int(o["problem_id"][3:]), t,
                    int(o.get("is_correct") or 0), int(o.get("attempts") or 0),
                    float(score) if score is not None else None)
        except Exception:
            return None


def extract_problem_events(config: Phase1Config, bundle: CatalogBundle) -> dict:
    out_path = config.path("problem_events.parquet")
    pid_ex = bundle.pid_ex
    ex_course = bundle.ex_course

    stats = {
        "rows": 0,
        "users": 0,
        "bad_rows": 0,
        "duplicate_user_problem_rows": 0,
        "noncontiguous_user_blocks": 0,
        "missing_exercise": 0,
        "missing_course": 0,
        "score_null": 0,
        "attempts_gt1": 0,
        "is_correct_1": 0,
        "year_hist": collections.Counter(),
        "month_hist": collections.Counter(),
        "min_submit_key": None,
        "max_submit_key": None,
        "max_user_rows": 0,
    }

    t0 = time.time()
    cur_uid = None
    cur_rows = []
    cur_pids = set()
    seen_users = set()
    total_rows = 0
    stop = False

    def flush_user():
        nonlocal cur_uid, cur_rows, cur_pids, total_rows, stop
        if cur_uid is None:
            return
        cur_rows.sort(key=lambda x: x[3])
        for row in cur_rows:
            w.add(row)
        total_rows += len(cur_rows)
        stats["max_user_rows"] = max(stats["max_user_rows"], len(cur_rows))
        cur_uid = None
        cur_rows = []
        cur_pids = set()
        if config.max_problem_rows and total_rows >= config.max_problem_rows:
            stop = True

    with ParquetBatchWriter(out_path, PROBLEM_EVENT_SCHEMA,
                            config.parquet_batch_rows, config.parquet_compression) as w:
        with open(config.user_problem, "rb") as f:
            for line in f:
                stats["rows"] += 1
                r = _extract(line)
                if r is None:
                    stats["bad_rows"] += 1
                    continue
                uid, pid, tb, corr, attempts, score = r
                try:
                    key = _tkey(tb)
                except Exception:
                    stats["bad_rows"] += 1
                    continue
                if uid != cur_uid:
                    flush_user()
                    if stop:
                        break
                    if uid in seen_users:
                        stats["noncontiguous_user_blocks"] += 1
                    seen_users.add(uid)
                    cur_uid = uid
                    stats["users"] += 1

                if pid in cur_pids:
                    stats["duplicate_user_problem_rows"] += 1
                else:
                    cur_pids.add(pid)

                ex = pid_ex.get(pid)
                course = ex_course.get(ex) if ex else None
                if ex is None:
                    stats["missing_exercise"] += 1
                if course is None:
                    stats["missing_course"] += 1

                if score is None:
                    stats["score_null"] += 1
                if attempts > 1:
                    stats["attempts_gt1"] += 1
                if corr == 1:
                    stats["is_correct_1"] += 1
                y = int(tb[0:4]); mo = int(tb[5:7])
                stats["year_hist"][y] += 1
                stats["month_hist"][f"{y}-{mo:02d}"] += 1
                if stats["min_submit_key"] is None or key < stats["min_submit_key"]:
                    stats["min_submit_key"] = key
                if stats["max_submit_key"] is None or key > stats["max_submit_key"]:
                    stats["max_submit_key"] = key

                cur_rows.append((uid, pid, tb.decode(), key, corr,
                                 min(max(attempts, 0), 32767), score, ex, course))

                if stats["rows"] % 2_000_000 == 0:
                    print(f"  problem rows={stats['rows']:,} users={stats['users']:,} "
                          f"elapsed={time.time()-t0:.0f}s", flush=True)
        if not stop:
            flush_user()

    stats["year_hist"] = dict(sorted(stats["year_hist"].items()))
    stats["month_hist"] = dict(sorted(stats["month_hist"].items()))
    stats["elapsed_seconds"] = round(time.time() - t0, 1)
    return stats
