"""Phase 4: simple baselines + evaluation pipeline on the frozen 1:99 samples.

Usage:
    python scripts/run_phase4.py --root data/processed/v3
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.baselines.heuristic import (
    AlwaysProblemScorer, PopularityScorer, RandomScorer, SameAsPrevScorer,
    TypePriorScorer, TypedScorer, estimate_type_prior, load_popularity,
)
from src.baselines.mf import MFConfig, MFScorer, train_mf
from src.evaluation_v3.evaluate import evaluate_scorer
from src.evaluation_v3.metrics import ranks_to_metrics
from src.data_mooccubex.parquet_utils import git_commit, now_iso, sha256_file, write_json


def _verify_metrics(pop_result: dict) -> dict:
    # synthetic checks
    ranks = np.array([1.0, 2.0, 3.0, 4.0, 101.0])
    m = ranks_to_metrics(ranks, ks=(5, 10))
    exp_ndcg5 = (1 / math.log2(2) + 1 / math.log2(3) + 1 / math.log2(4) + 1 / math.log2(5) + 0) / 5
    exp_mrr = (1 + 1 / 2 + 1 / 3 + 1 / 4 + 1 / 101) / 5
    synthetic_ok = (
        abs(m["HR@5"] - 0.8) < 1e-12
        and abs(m["NDCG@5"] - exp_ndcg5) < 1e-12
        and abs(m["MRR"] - exp_mrr) < 1e-12
    )
    # inf handling
    m_inf = ranks_to_metrics(np.array([1.0, np.inf]), ks=(1,))
    inf_ok = abs(m_inf["HR@1"] - 0.5) < 1e-12 and abs(m_inf["MRR"] - 0.5) < 1e-12
    # actual popularity ranks, independent recomputation
    ranks_saved = np.asarray(pop_result.get("_ranks", []), dtype=float)
    elig = np.asarray(pop_result.get("_eligible", []), dtype=bool)
    rep = np.asarray(pop_result.get("_repeat", []), dtype=bool)
    mask = elig & ~rep
    r = ranks_saved[mask]
    hr5 = float(np.mean(r <= 5)) if len(r) else 0.0
    ndcg5 = float(np.mean(np.where(r <= 5, 1 / np.log2(r + 1), 0))) if len(r) else 0.0
    mrr = float(np.mean(1 / r)) if len(r) else 0.0
    got = pop_result["protocols"]["filtered"]["all"]
    actual_ok = (
        abs(hr5 - got["HR@5"]) < 1e-12
        and abs(ndcg5 - got["NDCG@5"]) < 1e-12
        and abs(mrr - got["MRR"]) < 1e-12
    )
    return {
        "synthetic": {"metrics": m, "expected_ndcg5": exp_ndcg5,
                      "expected_mrr": exp_mrr, "pass": bool(synthetic_ok)},
        "inf_handling": {"metrics": m_inf, "pass": bool(inf_ok)},
        "actual_popularity_filtered": {
            "recomputed": {"HR@5": hr5, "NDCG@5": ndcg5, "MRR": mrr},
            "reported": {k: got[k] for k in ("HR@5", "NDCG@5", "MRR")},
            "pass": bool(actual_ok),
        },
        "pass": bool(synthetic_ok and inf_ok and actual_ok),
    }


def _markdown(summary: dict, path: Path) -> None:
    lines = ["# Phase 4 — Baseline Results", "",
             "Filtered（主）/ Full（补充）；Natural（主）/ Type-balanced（敏感性）。",
             "", "## Natural — Filtered", "",
             "| model | HR@5 | HR@10 | NDCG@5 | NDCG@10 | MRR | n |",
             "|---|---:|---:|---:|---:|---:|---:|"]
    for name, res in summary.items():
        m = res["natural"]["protocols"]["filtered"]["all"]
        lines.append(f"| {name} | {m['HR@5']:.4f} | {m['HR@10']:.4f} | "
                     f"{m['NDCG@5']:.4f} | {m['NDCG@10']:.4f} | {m['MRR']:.4f} | {m['n']} |")
    lines += ["", "## Natural — Full", "",
              "| model | HR@5 | HR@10 | NDCG@5 | NDCG@10 | MRR | n |",
              "|---|---:|---:|---:|---:|---:|---:|"]
    for name, res in summary.items():
        m = res["natural"]["protocols"]["full"]["all"]
        lines.append(f"| {name} | {m['HR@5']:.4f} | {m['HR@10']:.4f} | "
                     f"{m['NDCG@5']:.4f} | {m['NDCG@10']:.4f} | {m['MRR']:.4f} | {m['n']} |")
    lines += ["", "## Type-balanced — Filtered", "",
              "| model | HR@5 | HR@10 | NDCG@5 | NDCG@10 | MRR | n |",
              "|---|---:|---:|---:|---:|---:|---:|"]
    for name, res in summary.items():
        m = res["balanced"]["protocols"]["filtered"]["all"]
        lines.append(f"| {name} | {m['HR@5']:.4f} | {m['HR@10']:.4f} | "
                     f"{m['NDCG@5']:.4f} | {m['NDCG@10']:.4f} | {m['MRR']:.4f} | {m['n']} |")
    path.write_text("\n".join(lines), encoding="utf-8")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=r"data/processed/v3")
    ap.add_argument("--skip-mf", action="store_true")
    args = ap.parse_args()
    root = Path(args.root)
    out = root / "phase4"
    out.mkdir(parents=True, exist_ok=True)

    pop = load_popularity(root)
    prior = estimate_type_prior(root)
    print(f"[phase4] popularity items={len(pop):,}", flush=True)

    scorers = [
        PopularityScorer(pop),
        AlwaysProblemScorer(pop),
        SameAsPrevScorer(pop),
        TypePriorScorer(pop, prior),
        TypedScorer(pop, 0),
        TypedScorer(pop, 1),
        RandomScorer(2026),
    ]
    paths = {
        "natural": root / "phase3" / "samples_natural_test.parquet",
        "balanced": root / "phase3" / "samples_balanced_test.parquet",
    }

    summary = {}
    for sc in scorers:
        summary[sc.name] = {}
        for protocol, path in paths.items():
            keep = sc.name == "popularity" and protocol == "natural"
            print(f"[phase4] evaluating {sc.name} / {protocol} ...", flush=True)
            res = evaluate_scorer(sc, path, keep_ranks=keep)
            summary[sc.name][protocol] = res

    verification = _verify_metrics(summary["popularity"]["natural"])

    mf_summary = None
    if not args.skip_mf:
        print("[phase4] training MF ...", flush=True)
        trained = train_mf(root, out)
        mf = MFScorer(trained["model"], trained["item2idx"], trained["user2idx"], trained["device"])
        mf_summary = {}
        for protocol, path in paths.items():
            print(f"[phase4] evaluating mf / {protocol} ...", flush=True)
            mf_summary[protocol] = evaluate_scorer(mf, path)
        summary["mf"] = mf_summary

    write_json(out / "results_heuristic.json",
               {k: v for k, v in summary.items() if k != "mf"})
    if mf_summary is not None:
        write_json(out / "results_mf.json", mf_summary)
    write_json(out / "metrics_verification.json", verification)
    _markdown(summary, out / "summary.md")

    manifest = {
        "generated_at": now_iso(),
        "git_commit": git_commit(Path(__file__).resolve().parents[1]),
        "inputs": {},
        "outputs": {},
        "seed": 2026,
        "notes": [
            "1:99 sampled ranking, not full-catalog ranking.",
            "Filtered primary; Full supplementary; Non-repeat intermediate.",
            "Natural primary; Type-balanced sensitivity.",
        ],
    }
    for name in ("samples_natural_test.parquet", "samples_balanced_test.parquet"):
        p = root / "phase3" / name
        h, size = sha256_file(p)
        manifest["inputs"][name] = {"size": size, "sha256": h}
    for p in sorted(out.glob("*")):
        if p.is_file():
            manifest["outputs"][p.name] = p.stat().st_size
    write_json(out / "manifest_phase4.json", manifest)
    print("[phase4] metric verification pass:", verification["pass"], flush=True)
    print("[phase4] done", flush=True)
    return 0 if verification["pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
