"""Stable Video -> Course index mapping for Course-enhanced UniEduRec.

Eligibility:
  - candidate Video has a ccid->Course mapping;
  - Course has >= 1 positive training interaction (Phase 4 training pairs);
  - Course has >= 2 candidate Videos.
Otherwise index 0 (fallback / no Course).
"""
from __future__ import annotations

import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import torch


def build_course_index(root: Path, key2idx: dict, n_items: int):
    cat = pq.read_table(root / "catalog_video.parquet",
                        columns=["ccid", "course_id"]).to_pylist()
    ccid_courses = defaultdict(set)
    for r in cat:
        c = r["course_id"]
        if c is None or c == "":
            continue
        ccid_courses[r["ccid"]].add(c)

    pool = pq.read_table(root / "phase3" / "candidate_pool.parquet",
                         columns=["item_id", "item_type"]).to_pylist()
    video_pool = [r["item_id"] for r in pool if int(r["item_type"]) == 0]
    mapped = {}
    multi = []
    for v in video_pool:
        cs = ccid_courses.get(v, ())
        if len(cs) == 1:
            mapped[v] = next(iter(cs))
        elif len(cs) > 1:
            multi.append(v)

    course_videos = defaultdict(set)
    for v, c in mapped.items():
        course_videos[c].add(v)

    pos_count = Counter()
    pf = pq.ParquetFile(root / "phase4" / "training_pairs.parquet")
    for batch in pf.iter_batches(batch_size=8192,
                                 columns=["positive_key", "positive_type"]):
        d = batch.to_pydict()
        for k, t in zip(d["positive_key"], d["positive_type"]):
            if int(t) == 0 and k.startswith("V:"):
                pos_count[k[2:]] += 1
    course_pos = {c: sum(pos_count.get(v, 0) for v in vs)
                  for c, vs in course_videos.items()}

    eligible_courses = sorted(
        c for c, vs in course_videos.items()
        if len(vs) >= 2 and course_pos.get(c, 0) > 0
    )
    c2idx = {c: i + 1 for i, c in enumerate(eligible_courses)}
    course_idx = np.zeros(n_items, dtype=np.int64)
    used_videos = 0
    missing_item_idx = 0
    for v, c in mapped.items():
        if c not in c2idx:
            continue
        idx = key2idx.get("V:" + v)
        if idx is None:
            missing_item_idx += 1
            continue
        course_idx[idx] = c2idx[c]
        used_videos += 1

    cold = [v for v in video_pool if pos_count.get(v, 0) == 0]
    cold_used = [v for v in cold if v in mapped and mapped[v] in c2idx]
    stats = {
        "candidate_video": len(video_pool),
        "mapped": len(mapped),
        "unmapped": len(video_pool) - len(mapped),
        "candidate_multi_course": len(multi),
        "courses_all": len(course_videos),
        "courses_zero_signal": sum(1 for c in course_videos if course_pos.get(c, 0) == 0),
        "singleton_courses": sum(1 for c in course_videos if len(course_videos[c]) == 1),
        "eligible_courses": len(eligible_courses),
        "videos_using_course": used_videos,
        "videos_using_course_share": used_videos / len(video_pool),
        "cold_videos": len(cold),
        "cold_videos_using_course": len(cold_used),
        "cold_videos_using_course_share_of_cold": len(cold_used) / len(cold) if cold else None,
        "missing_item_idx": missing_item_idx,
        "course_pos_buckets_used": {},
        "eligible_course_ids": eligible_courses,
    }
    for b in ("1", "2-5", "6-20", "21-100", ">100"):
        if b == "1":
            vals = [c for c in eligible_courses if course_pos.get(c, 0) == 1]
        elif b == "2-5":
            vals = [c for c in eligible_courses if 2 <= course_pos.get(c, 0) <= 5]
        elif b == "6-20":
            vals = [c for c in eligible_courses if 6 <= course_pos.get(c, 0) <= 20]
        elif b == "21-100":
            vals = [c for c in eligible_courses if 21 <= course_pos.get(c, 0) <= 100]
        else:
            vals = [c for c in eligible_courses if course_pos.get(c, 0) > 100]
        stats["course_pos_buckets_used"][b] = len(vals)
    return torch.from_numpy(course_idx), len(eligible_courses), stats, course_pos, c2idx
