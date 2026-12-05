"""Stream user-video.json into valid30 video events."""
from __future__ import annotations

import datetime
import json
import time
from pathlib import Path

import pyarrow as pa

from .catalog import CatalogBundle
from .config import Phase1Config
from .parquet_utils import ParquetBatchWriter

VIDEO_EVENT_SCHEMA = pa.schema([
    ("user_id", pa.string()),
    ("video_id", pa.string()),
    ("ccid", pa.string()),
    ("course_id", pa.string()),
    ("ts_raw_epoch", pa.int64()),
    ("ts_utc8", pa.string()),
    ("ts_key", pa.int64()),
    ("watched_union_s", pa.float32()),
    ("watched_sum_s", pa.float32()),
    ("n_segments", pa.int32()),
    ("first_segment_ts", pa.int64()),
])


def union_len(intervals) -> float:
    iv = sorted((max(0.0, a), max(0.0, b)) for a, b in intervals if b > a)
    total = 0.0
    cur_s = cur_e = None
    for s, e in iv:
        if cur_s is None:
            cur_s, cur_e = s, e
        elif s <= cur_e:
            cur_e = max(cur_e, e)
        else:
            total += cur_e - cur_s
            cur_s, cur_e = s, e
    if cur_s is not None:
        total += cur_e - cur_s
    return total


def _to_local(epoch: float, offset_hours: int = 8) -> tuple[str, int]:
    dt = datetime.datetime.utcfromtimestamp(float(epoch) + offset_hours * 3600)
    s = dt.strftime("%Y-%m-%d %H:%M:%S")
    key = (dt.year * 10**10 + dt.month * 10**8 + dt.day * 10**6
           + dt.hour * 10**4 + dt.minute * 10**2 + dt.second)
    return s, key


def extract_video_events(config: Phase1Config, bundle: CatalogBundle) -> dict:
    """Write video_events.parquet and return statistics."""
    out_path = config.path("video_events.parquet")
    v2c = bundle.v2c
    ccid_course = bundle.ccid_course

    stats = {
        "users": 0,
        "raw_entries": 0,
        "segments": 0,
        "valid30": 0,
        "valid60": 0,
        "bad_lines": 0,
        "entries_without_timestamp": 0,
        "entries_without_ccid": 0,
        "entries_without_course": 0,
        "out_of_range_events": 0,
        "min_ts_key": None,
        "max_ts_key": None,
    }

    t0 = time.time()
    with ParquetBatchWriter(out_path, VIDEO_EVENT_SCHEMA,
                            config.parquet_batch_rows, config.parquet_compression) as w:
        with open(config.user_video, encoding="utf-8") as f:
            for line in f:
                try:
                    o = json.loads(line)
                except Exception:
                    stats["bad_lines"] += 1
                    continue
                uid = o.get("user_id")
                seq = o.get("seq") or []
                stats["users"] += 1
                stats["raw_entries"] += len(seq)

                events = []
                for it in seq:
                    vid = it.get("video_id")
                    segs = it.get("segment") or []
                    stats["segments"] += len(segs)
                    intervals = []
                    sum_w = 0.0
                    first_ts = None
                    for s in segs:
                        try:
                            a = float(s.get("start_point"))
                            b = float(s.get("end_point"))
                        except Exception:
                            continue
                        if b > a:
                            intervals.append((a, b))
                            sum_w += b - a
                        t = s.get("local_start_time")
                        if t:
                            try:
                                t = float(t)
                            except Exception:
                                continue
                            if first_ts is None or t < first_ts:
                                first_ts = t
                    ul = union_len(intervals)
                    if ul >= config.video_sensitivity_seconds:
                        stats["valid60"] += 1
                    if ul < config.video_min_seconds:
                        continue
                    stats["valid30"] += 1
                    if first_ts is None:
                        stats["entries_without_timestamp"] += 1
                        continue
                    ccid = v2c.get(vid)
                    if ccid is None:
                        stats["entries_without_ccid"] += 1
                    course = ccid_course.get(ccid) if ccid else None
                    if course is None:
                        stats["entries_without_course"] += 1
                    ts_utc8, ts_key = _to_local(first_ts, config.utc_offset_hours)
                    if ts_key < 20190101000000 or ts_key > 20211231235959:
                        stats["out_of_range_events"] += 1
                    if stats["min_ts_key"] is None or ts_key < stats["min_ts_key"]:
                        stats["min_ts_key"] = ts_key
                    if stats["max_ts_key"] is None or ts_key > stats["max_ts_key"]:
                        stats["max_ts_key"] = ts_key
                    events.append((
                        uid, vid, ccid, course, int(first_ts), ts_utc8, ts_key,
                        float(ul), float(sum_w), len(segs), int(first_ts),
                    ))

                events.sort(key=lambda x: x[6])
                for e in events:
                    w.add(e)

                if config.max_video_users and stats["users"] >= config.max_video_users:
                    break
                if stats["users"] % 50_000 == 0:
                    print(f"  video users={stats['users']:,} valid30={stats['valid30']:,} "
                          f"elapsed={time.time()-t0:.0f}s", flush=True)

    stats["elapsed_seconds"] = round(time.time() - t0, 1)
    return stats
