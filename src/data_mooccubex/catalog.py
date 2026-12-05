"""Build video/problem/exercise/course catalogs from MOOCCubeX entities."""
from __future__ import annotations

import collections
import json
import zipfile
from dataclasses import dataclass, field
from pathlib import Path

import pyarrow as pa

from .config import Phase1Config
from .parquet_utils import ParquetBatchWriter


VIDEO_CATALOG_SCHEMA = pa.schema([
    ("video_id", pa.string()),
    ("ccid", pa.string()),
    ("course_id", pa.string()),
    ("chapter", pa.string()),
    ("title", pa.string()),
    ("subtitle_duration_s", pa.float32()),
    ("has_subtitle", pa.bool_()),
])

PROBLEM_CATALOG_SCHEMA = pa.schema([
    ("problem_id", pa.int64()),
    ("exercise_id", pa.string()),
    ("course_id", pa.string()),
    ("type", pa.int16()),
    ("typetext", pa.string()),
    ("score", pa.float32()),
    ("language", pa.string()),
    ("title", pa.string()),
    ("context_id", pa.string()),
    ("content", pa.string()),
])

EXERCISE_CATALOG_SCHEMA = pa.schema([
    ("exercise_id", pa.string()),
    ("course_ids", pa.string()),
    ("problem_count", pa.int32()),
])

COURSE_CATALOG_SCHEMA = pa.schema([
    ("course_id", pa.string()),
    ("name", pa.string()),
    ("field", pa.string()),
    ("video_count", pa.int32()),
    ("exercise_count", pa.int32()),
])


@dataclass
class CatalogBundle:
    """In-memory joins needed by event extraction.

    v2c:        video_id -> ccid
    vid_course: video_id -> first course_id (nullable)
    pid_ex:     problem_id(int) -> exercise_id
    ex_course:  exercise_id -> first course_id (nullable)
    ex_context: exercise_id -> context_id JSON string
    paths:      catalog parquet paths
    stats:      catalog statistics
    """

    v2c: dict[str, str] = field(default_factory=dict)
    vid_course: dict[str, str | None] = field(default_factory=dict)
    ccid_course: dict[str, str] = field(default_factory=dict)
    pid_ex: dict[int, str] = field(default_factory=dict)
    ex_course: dict[str, str | None] = field(default_factory=dict)
    ex_context: dict[str, str] = field(default_factory=dict)
    paths: dict[str, Path] = field(default_factory=dict)
    stats: dict = field(default_factory=dict)


def _ctx_json(ctx) -> str:
    if not ctx:
        return ""
    return json.dumps(list(ctx), separators=(",", ":"))


def _read_course(zf: zipfile.ZipFile):
    vid_course: dict[str, str] = {}
    vid_chapter: dict[str, str] = {}
    vid_title: dict[str, str] = {}
    ex_courses: dict[str, set[str]] = collections.defaultdict(set)
    course_info: dict[str, dict] = {}
    course_video_count: collections.Counter = collections.Counter()
    course_exercise_count: collections.Counter = collections.Counter()

    with zf.open("MOOCCubeX/entities/course.json") as f:
        for line in f:
            o = json.loads(line)
            cid = o["id"]
            course_info[cid] = {
                "name": o.get("name") or "",
                "field": ";".join(o.get("field") or []),
            }
            for r in o.get("resource") or []:
                rid = r.get("resource_id") or ""
                if rid.startswith("V_"):
                    course_video_count[cid] += 1
                    if rid not in vid_course:
                        vid_course[rid] = cid
                        vid_chapter[rid] = r.get("chapter") or ""
                        titles = r.get("titles") or []
                        vid_title[rid] = " / ".join(t for t in titles if t)
                elif rid.startswith("Ex_"):
                    course_exercise_count[cid] += 1
                    ex_courses[rid].add(cid)
    return (vid_course, vid_chapter, vid_title, ex_courses, course_info,
            course_video_count, course_exercise_count)


def _read_video_id_ccid(zf: zipfile.ZipFile) -> dict[str, str]:
    v2c: dict[str, str] = {}
    with zf.open("MOOCCubeX/relations/video_id-ccid.txt") as f:
        for line in f:
            s = line.decode().strip()
            if not s:
                continue
            a, b = s.split("\t")
            v2c[a] = b
    return v2c


def _read_video_durations(zf: zipfile.ZipFile) -> tuple[dict[str, float], set[str]]:
    dur: dict[str, float] = {}
    has: set[str] = set()
    with zf.open("MOOCCubeX/entities/video.json") as f:
        for line in f:
            o = json.loads(line)
            ccid = o.get("ccid")
            if not ccid:
                continue
            has.add(ccid)
            ends = o.get("end") or []
            if ends:
                try:
                    dur[ccid] = float(max(float(x) for x in ends))
                except Exception:
                    pass
    return dur, has


def build_catalogs(config: Phase1Config) -> CatalogBundle:
    """Read entity/relation members and write catalog parquet files."""
    config.ensure_out()
    bundle = CatalogBundle()

    with zipfile.ZipFile(config.zip_path) as zf:
        (vid_course, vid_chapter, vid_title, ex_courses, course_info,
         course_video_count, course_exercise_count) = _read_course(zf)
        v2c = _read_video_id_ccid(zf)
        dur, has_sub = _read_video_durations(zf)

        bundle.v2c = v2c
        bundle.vid_course = {vid: vid_course.get(vid) for vid in vid_course}
        # ccid-level course mapping matches the audit's coverage metric and is
        # robust to multiple video_id display variants of the same ccid.
        ccid_course: dict[str, str] = {}
        for vid, cid in vid_course.items():
            cc = v2c.get(vid)
            if cc and cc not in ccid_course:
                ccid_course[cc] = cid
        bundle.ccid_course = ccid_course

        # ---- video catalog: all video_ids in v2c or course.json ----
        video_path = config.path("catalog_video.parquet")
        all_vids = set(v2c) | set(vid_course)
        with ParquetBatchWriter(video_path, VIDEO_CATALOG_SCHEMA,
                                config.parquet_batch_rows, config.parquet_compression) as w:
            for vid in all_vids:
                ccid = v2c.get(vid)
                w.add((
                    vid,
                    ccid,
                    ccid_course.get(ccid) if ccid else vid_course.get(vid),
                    vid_chapter.get(vid, ""),
                    vid_title.get(vid, ""),
                    dur.get(ccid) if ccid else None,
                    (ccid in has_sub) if ccid else False,
                ))
        bundle.paths["catalog_video"] = video_path

        # ---- problem catalog + joins ----
        problem_path = config.path("catalog_problem.parquet")
        ex_context: dict[str, str] = {}
        ex_course: dict[str, str | None] = {}
        course_ex_sets = ex_courses
        exercise_count: collections.Counter = collections.Counter()
        n_problem = 0
        inconsistent_ex_ctx = 0

        with ParquetBatchWriter(problem_path, PROBLEM_CATALOG_SCHEMA,
                                config.parquet_batch_rows, config.parquet_compression) as w:
            with zf.open("MOOCCubeX/entities/problem.json") as f:
                for line in f:
                    o = json.loads(line)
                    pid = int(o["problem_id"])
                    ex = o.get("exercise_id") or ""
                    ctx = _ctx_json(o.get("context_id") or [])
                    if ex:
                        prev = ex_context.get(ex)
                        if prev is None:
                            ex_context[ex] = ctx
                        elif prev != ctx:
                            inconsistent_ex_ctx += 1
                        exercise_count[ex] += 1
                        cs = sorted(course_ex_sets.get(ex) or [])
                        if cs and ex not in ex_course:
                            ex_course[ex] = cs[0]
                    bundle.pid_ex[pid] = ex
                    w.add((
                        pid,
                        ex,
                        (sorted(course_ex_sets.get(ex) or [None])[0]
                         if course_ex_sets.get(ex) else None),
                        int(o.get("type") or 0),
                        o.get("typetext") or "",
                        float(o["score"]) if o.get("score") is not None else None,
                        o.get("language") or "",
                        o.get("title") or "",
                        ctx,
                        (o.get("content") or "") if config.include_problem_content else "",
                    ))
                    n_problem += 1
        bundle.paths["catalog_problem"] = problem_path
        bundle.ex_context = ex_context
        bundle.ex_course = ex_course

        # ---- exercise catalog: union(problem exercises, course exercises) ----
        exercise_path = config.path("catalog_exercise.parquet")
        all_ex = set(ex_context) | set(course_ex_sets)
        with ParquetBatchWriter(exercise_path, EXERCISE_CATALOG_SCHEMA,
                                config.parquet_batch_rows, config.parquet_compression) as w:
            for ex in sorted(all_ex):
                cs = sorted(course_ex_sets.get(ex) or [])
                w.add((ex, ";".join(cs), int(exercise_count.get(ex, 0))))
        bundle.paths["catalog_exercise"] = exercise_path

        # ---- course catalog ----
        course_path = config.path("catalog_course.parquet")
        with ParquetBatchWriter(course_path, COURSE_CATALOG_SCHEMA,
                                config.parquet_batch_rows, config.parquet_compression) as w:
            for cid in sorted(course_info):
                info = course_info[cid]
                w.add((
                    cid,
                    info["name"],
                    info["field"],
                    int(course_video_count.get(cid, 0)),
                    int(course_exercise_count.get(cid, 0)),
                ))
        bundle.paths["catalog_course"] = course_path

        bundle.stats = {
            "courses": len(course_info),
            "course_video_resources": len(vid_course),
            "course_exercise_resources": len(course_ex_sets),
            "video_ids_with_ccid": len(v2c),
            "video_ids_in_catalog": len(all_vids),
            "video_ids_with_subtitle": len(has_sub),
            "video_ccids_with_course": len(ccid_course),
            "problems": n_problem,
            "exercises_in_problem_json": len(ex_context),
            "exercises_in_course": len(course_ex_sets),
            "exercise_catalog": len(all_ex),
            "problems_in_course_exercises": sum(v for e, v in exercise_count.items() if e in course_ex_sets),
            "inconsistent_exercise_context_vectors": inconsistent_ex_ctx,
        }
    return bundle
