"""M1a side-info and target-relative-age features.

Target-relative-age is computed as:
    age_seconds = target_ts_epoch - history_event_ts_epoch
for each history event, using only events before the target event.

Bucket 0 is reserved for padding/invalid. age == 0 is a valid bucket (1).
"""
from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import torch


# 0: padding/invalid; 1: age=0; 2..9: positive intervals
AGE_EDGES = (0, 60, 300, 1800, 7200, 21600, 86400, 604800)
N_AGE_BUCKETS = 10


def age_bucket(age_seconds) -> int:
    """Return 0 for padding/invalid; 1 for age=0; 2..9 for intervals."""
    if age_seconds is None or age_seconds < 0:
        return 0
    if age_seconds == 0:
        return 1
    for i, e in enumerate(AGE_EDGES):
        if age_seconds <= e:
            # i=0 edge 0 handled by age==0 above; intervals start bucket 2
            return i + 1
    return 9


def ts_keys_to_epoch(ts_keys) -> np.ndarray:
    """Vectorized UTC+8 operational key -> epoch seconds (naive wall time)."""
    ts = np.asarray(ts_keys, dtype=np.int64)
    y = ts // 10**10; mo = (ts // 10**8) % 100; d = (ts // 10**6) % 100
    h = (ts // 10**4) % 100; mi = (ts // 100) % 100; sec = ts % 100
    y_adj = y - (mo <= 2)
    era = y_adj // 400
    yoe = y_adj - era * 400
    m_adj = np.where(mo > 2, mo - 3, mo + 9)
    doy = (153 * m_adj + 2) // 5 + d - 1
    doe = yoe * 365 + yoe // 4 - yoe // 100 + doy
    days = era * 146097 + doe - 719468
    return (days * 86400 + h * 3600 + mi * 60 + sec).astype(np.float64)


def parse_ts_key(ts_key: int) -> float:
    return float(ts_keys_to_epoch(np.asarray([int(ts_key)]))[0])


def build_side_maps(root: Path, key2idx: dict, n_items: int):
    """Stable item_idx -> course/exercise index; index 0 = unknown."""
    ccid_course = {}
    for r in pq.read_table(root / "catalog_video.parquet",
                           columns=["ccid", "course_id"]).to_pylist():
        if r["course_id"]:
            ccid_course[r["ccid"]] = r["course_id"]
    courses = sorted(set(ccid_course.values()))
    c2idx = {c: i + 1 for i, c in enumerate(courses)}
    video_course_idx = np.zeros(n_items, dtype=np.int32)
    for key, idx in key2idx.items():
        if key.startswith("V:"):
            c = ccid_course.get(key[2:])
            if c:
                video_course_idx[idx] = c2idx[c]

    p2ex = {}
    for r in pq.read_table(root / "catalog_problem.parquet",
                           columns=["problem_id", "exercise_id"]).to_pylist():
        if r["exercise_id"]:
            p2ex[str(r["problem_id"])] = r["exercise_id"]
    exercises = sorted(set(p2ex.values()))
    e2idx = {e: i + 1 for i, e in enumerate(exercises)}
    problem_exercise_idx = np.zeros(n_items, dtype=np.int32)
    for key, idx in key2idx.items():
        if key.startswith("P:"):
            e = p2ex.get(key[2:])
            if e:
                problem_exercise_idx[idx] = e2idx[e]

    stats = {
        "n_courses": len(courses), "n_exercises": len(exercises),
        "video_items_with_course": int((video_course_idx > 0).sum()),
        "problem_items_with_exercise": int((problem_exercise_idx > 0).sum()),
    }
    return (torch.from_numpy(video_course_idx), torch.from_numpy(problem_exercise_idx),
            len(courses), len(exercises), stats)


def load_events_ts(root: Path, key2idx: dict):
    """user -> (item_idx int32, type int8, event_idx int32, ts_key int64, epoch float64)."""
    out = {}
    cur_uid = None
    items, types, eidxs, tss, epochs = [], [], [], [], []
    pf = pq.ParquetFile(root / "phase2" / "events_s0.parquet")
    for batch in pf.iter_batches(batch_size=262144,
                                 columns=["user_id", "event_idx", "event_type",
                                          "item_id", "ts_key"]):
        d = batch.to_pydict()
        ep_batch = ts_keys_to_epoch(d["ts_key"])
        for j, (uid, eidx, typ, item, ts) in enumerate(zip(d["user_id"], d["event_idx"],
                                                           d["event_type"], d["item_id"], d["ts_key"])):
            if uid != cur_uid:
                if cur_uid is not None:
                    out[cur_uid] = (np.asarray(items, dtype=np.int32),
                                    np.asarray(types, dtype=np.int8),
                                    np.asarray(eidxs, dtype=np.int32),
                                    np.asarray(tss, dtype=np.int64),
                                    np.asarray(epochs, dtype=np.float64))
                cur_uid = uid; items=[]; types=[]; eidxs=[]; tss=[]; epochs=[]
            typ = int(typ)
            key = ("V:" if typ == 0 else "P:") + str(item)
            items.append(int(key2idx.get(key, 0)))
            types.append(typ); eidxs.append(int(eidx)); tss.append(int(ts))
            epochs.append(float(ep_batch[j]))
    if cur_uid is not None:
        out[cur_uid] = (np.asarray(items, dtype=np.int32),
                        np.asarray(types, dtype=np.int8),
                        np.asarray(eidxs, dtype=np.int32),
                        np.asarray(tss, dtype=np.int64),
                        np.asarray(epochs, dtype=np.float64))
    return out


def _pad(items, types, ages, L):
    n = len(items)
    items = list(items[-L:]); types = list(types[-L:]); ages = list(ages[-L:])
    n = min(n, L)
    return (items + [0] * (L - n), types + [0] * (L - n),
            [True] * n + [False] * (L - n), ages + [0] * (L - n))


def dual_seq_m1a(events, target_idx: int, target_epoch: float, L: int):
    """Return video/problem (items,types,mask,age_bucket) using only events < target."""
    items, types, eidx, _, epochs = events
    n = int(np.searchsorted(eidx, target_idx, side="left"))
    it = items[:n]; ty = types[:n]; ep = epochs[:n]
    v_idx = np.where(ty == 0)[0]; p_idx = np.where(ty == 1)[0]
    def build(sel, ttype):
        if len(sel) == 0:
            return _pad([], [], [], L)
        a = it[sel][-L:]; t = [ttype] * min(len(sel), L)
        ages = [age_bucket(target_epoch - ep[j]) for j in sel[-L:]]
        return _pad(a.tolist(), t, ages, L)
    return build(v_idx, 0), build(p_idx, 1)
