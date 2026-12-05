"""Phase 1 orchestrator: MOOCCubeX -> V3 event tables + catalogs + stats + manifest.

Usage:
    python -m src.data_mooccubex.run_phase1 \
        --raw-root data/MOOCCubeX \
        --out-root data/processed/v3

Dev/sampling:
    ... --max-problem-rows 1000000 --max-video-users 5000
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .catalog import CatalogBundle, build_catalogs
from .config import Phase1Config
from .extract_problem import extract_problem_events
from .extract_video import extract_video_events
from .parquet_utils import git_commit, now_iso, write_json


def _load_joins_from_catalogs(config: Phase1Config):
    """Rebuild the in-memory joins from catalog_problem.parquet."""
    import pyarrow.parquet as pq

    path = config.path("catalog_problem.parquet")
    if not path.exists():
        raise FileNotFoundError(f"catalog not found: {path}")
    table = pq.read_table(path, columns=["problem_id", "exercise_id", "course_id", "context_id"])
    pid_ex = {}
    ex_course = {}
    ex_context = {}
    for pid, ex, course, ctx in zip(
        table.column("problem_id").to_pylist(),
        table.column("exercise_id").to_pylist(),
        table.column("course_id").to_pylist(),
        table.column("context_id").to_pylist(),
    ):
        pid_ex[int(pid)] = ex or ""
        if ex and ex not in ex_course:
            ex_course[ex] = course
            ex_context[ex] = ctx or ""

    vpath = config.path("catalog_video.parquet")
    v2c = {}
    vid_course = {}
    ccid_course = {}
    if vpath.exists():
        vt = pq.read_table(vpath, columns=["video_id", "ccid", "course_id"])
        for vid, ccid, course in zip(
            vt.column("video_id").to_pylist(),
            vt.column("ccid").to_pylist(),
            vt.column("course_id").to_pylist(),
        ):
            if ccid:
                v2c[vid] = ccid
                if course and ccid not in ccid_course:
                    ccid_course[ccid] = course
            vid_course[vid] = course

    return CatalogBundle(v2c=v2c, vid_course=vid_course, ccid_course=ccid_course,
                         pid_ex=pid_ex, ex_course=ex_course, ex_context=ex_context,
                         paths={"catalog_problem": path, "catalog_video": vpath})


def _input_checksums(raw_root: Path) -> dict:
    """Prefer the audit checksum file; never recompute 25GB unless asked."""
    audit = Path(__file__).resolve().parents[2] / "docs" / "audit" / "checksums.json"
    out = {}
    if audit.exists():
        with open(audit, encoding="utf-8") as f:
            data = json.load(f)
        for name, meta in (data.get("plain_files") or {}).items():
            out[name] = {"size": meta.get("size"), "sha256": meta.get("sha256")}
    return out


def _output_sizes(config: Phase1Config) -> dict:
    out = {}
    for p in sorted(config.out_root.glob("*")):
        if p.is_file():
            out[p.name] = p.stat().st_size
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="UniEduRec V3 Phase 1 data preprocessing")
    ap.add_argument("--raw-root", default=r"data/MOOCCubeX")
    ap.add_argument("--out-root", default=r"data/processed/v3")
    ap.add_argument("--video-min-seconds", type=float, default=30.0)
    ap.add_argument("--utc-offset-hours", type=int, default=8)
    ap.add_argument("--parquet-batch-rows", type=int, default=200_000)
    ap.add_argument("--max-video-users", type=int, default=None)
    ap.add_argument("--max-problem-rows", type=int, default=None)
    ap.add_argument("--skip-video", action="store_true")
    ap.add_argument("--skip-problem", action="store_true")
    ap.add_argument("--reuse-catalogs", action="store_true")
    ap.add_argument("--include-problem-content", action="store_true")
    args = ap.parse_args(argv)

    config = Phase1Config(
        raw_root=Path(args.raw_root),
        out_root=Path(args.out_root),
        video_min_seconds=args.video_min_seconds,
        utc_offset_hours=args.utc_offset_hours,
        parquet_batch_rows=args.parquet_batch_rows,
        max_video_users=args.max_video_users,
        max_problem_rows=args.max_problem_rows,
        skip_video=args.skip_video,
        skip_problem=args.skip_problem,
        reuse_catalogs=args.reuse_catalogs,
        include_problem_content=args.include_problem_content,
    )
    config.ensure_out()
    print(f"raw_root={config.raw_root}")
    print(f"out_root={config.out_root}")

    # preserve sections that are intentionally skipped on partial reruns
    existing = {}
    stats_path = config.path("stats.json")
    if stats_path.exists():
        try:
            with open(stats_path, encoding="utf-8") as f:
                existing = json.load(f)
        except Exception:
            existing = {}

    # ---- catalogs ----
    if config.reuse_catalogs:
        print("[catalog] reuse existing parquet files", flush=True)
        bundle = _load_joins_from_catalogs(config)
        bundle.stats = {"reused": True}
        catalog_stats = existing.get("catalog", bundle.stats)
    else:
        print("[catalog] building catalogs ...", flush=True)
        bundle = build_catalogs(config)
        print(f"[catalog] {json.dumps(bundle.stats, ensure_ascii=False)}", flush=True)
        catalog_stats = bundle.stats

    # ---- events ----
    if config.skip_video:
        video_stats = existing.get("video")
        print("[video] skipped; preserving existing stats", flush=True)
    else:
        print("[video] extracting events ...", flush=True)
        video_stats = extract_video_events(config, bundle)
        print(f"[video] {json.dumps(video_stats, ensure_ascii=False)}", flush=True)

    if config.skip_problem:
        problem_stats = existing.get("problem")
        print("[problem] skipped; preserving existing stats", flush=True)
    else:
        print("[problem] extracting events ...", flush=True)
        problem_stats = extract_problem_events(config, bundle)
        print(f"[problem] {json.dumps(problem_stats, ensure_ascii=False)}", flush=True)

    # ---- stats ----
    stats = {
        "generated_at": now_iso(),
        "config": {
            "raw_root": str(config.raw_root),
            "out_root": str(config.out_root),
            "video_min_seconds": config.video_min_seconds,
            "utc_offset_hours": config.utc_offset_hours,
            "max_video_users": config.max_video_users,
            "max_problem_rows": config.max_problem_rows,
            "include_problem_content": config.include_problem_content,
            "skip_video": config.skip_video,
            "skip_problem": config.skip_problem,
            "reuse_catalogs": config.reuse_catalogs,
        },
        "catalog": catalog_stats,
        "video": video_stats,
        "problem": problem_stats,
        "notes": [
            "Video timestamps are written as raw epoch and UTC+8 operational key.",
            "Original timestamps are preserved; no source timezone metadata exists.",
            "problem_events omits context_id; it is stored in catalog_problem.parquet and joins by exercise_id.",
            "Problem rows are sorted by submit_key within each user.",
            "Video events are sorted by ts_key within each user.",
            "Out-of-range video events (ts_key outside 2019-2021) are retained and counted; Phase 2 filters by ts_key.",
            "attempts is aggregated and is never expanded into multiple rows.",
        ],
    }
    write_json(config.path("stats.json"), stats)

    # ---- manifest ----
    manifest = {
        "generated_at": now_iso(),
        "git_commit": git_commit(Path(__file__).resolve().parents[2]),
        "config": stats["config"],
        "inputs": _input_checksums(config.raw_root),
        "outputs": _output_sizes(config),
        "notes": stats["notes"],
    }
    write_json(config.path("manifest.json"), manifest)

    print("[done] stats.json / manifest.json written", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
