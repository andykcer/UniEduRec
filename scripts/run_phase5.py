"""Phase 5: audited MF v2 + SASRec + Dual-stream baselines."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.baselines.mf import MFScorer, train_mf_v2
from src.baselines.sequence_models import (
    DualStreamScorer, SASRecScorer, SeqConfig, train_model,
)
from src.evaluation_v3.evaluate import evaluate_scorer
from src.data_mooccubex.parquet_utils import git_commit, now_iso, sha256_file, write_json


def _eval_all(scorer, paths, batch_size):
    out = {}
    for name, path in paths.items():
        print(f"[phase5] evaluating {scorer.name if hasattr(scorer,'name') else type(scorer).__name__} / {name}", flush=True)
        out[name] = evaluate_scorer(scorer, path, batch_size=batch_size)
    return out


def _markdown(results: dict, path: Path):
    lines = ["# Phase 5 — SASRec / Dual-stream / MF v2", "",
             "Filtered（主）/ Full（补充）；Natural（主）/ Type-balanced（敏感性）。", ""]
    for protocol in ("natural", "balanced"):
        for mode in ("filtered", "full"):
            lines += [f"## {protocol} — {mode}", "",
                      "| model | HR@5 | HR@10 | NDCG@5 | NDCG@10 | MRR | n |",
                      "|---|---:|---:|---:|---:|---:|---:|"]
            for name, res in results.items():
                if protocol not in res:
                    continue
                m = res[protocol]["protocols"][mode]["all"]
                lines.append(f"| {name} | {m['HR@5']:.4f} | {m['HR@10']:.4f} | "
                             f"{m['NDCG@5']:.4f} | {m['NDCG@10']:.4f} | {m['MRR']:.4f} | {m['n']} |")
            lines.append("")
    path.write_text("\n".join(lines), encoding="utf-8")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=r"data/processed/v3")
    ap.add_argument("--skip-mf", action="store_true")
    ap.add_argument("--skip-sasrec", action="store_true")
    ap.add_argument("--skip-dual", action="store_true")
    ap.add_argument("--train-records", type=int, default=300_000)
    ap.add_argument("--epochs", type=int, default=1)
    args = ap.parse_args()
    root = Path(args.root)
    out = root / "phase5"
    out.mkdir(parents=True, exist_ok=True)
    paths = {
        "natural": root / "phase3" / "samples_natural_test.parquet",
        "balanced": root / "phase3" / "samples_balanced_test.parquet",
    }

    results = {}

    if not args.skip_mf:
        print("[phase5] MF v2 ...", flush=True)
        mf_tr = train_mf_v2(root, out)
        mf = MFScorer(mf_tr["model"], mf_tr["item2idx"], mf_tr["user2idx"],
                      mf_tr["device"], typed=True)
        results["mf_v2"] = _eval_all(mf, paths, 2048)
        write_json(out / "results_mf_v2.json", results["mf_v2"])
    elif (out / "results_mf_v2.json").exists():
        results["mf_v2"] = json.loads((out / "results_mf_v2.json").read_text(encoding="utf-8"))

    cfg = SeqConfig(max_train_records=args.train_records, epochs=args.epochs)
    if not args.skip_sasrec:
        print("[phase5] SASRec ...", flush=True)
        sas = train_model(root, out, "sasrec", cfg)
        scorer = SASRecScorer(sas["model"], sas["key2idx"], sas["events"],
                              sas["device"], max_len=cfg.max_len)
        results["sasrec"] = _eval_all(scorer, paths, 1024)
        write_json(out / "results_sasrec.json", results["sasrec"])

    if not args.skip_dual:
        print("[phase5] Dual-stream ...", flush=True)
        dual = train_model(root, out, "dualstream", cfg)
        scorer = DualStreamScorer(dual["model"], dual["key2idx"], dual["events"],
                                  dual["device"], max_len=cfg.max_len)
        results["dualstream"] = _eval_all(scorer, paths, 1024)
        write_json(out / "results_dualstream.json", results["dualstream"])

    # include Phase 4 references
    refs = {}
    p4 = root / "phase4"
    if (p4 / "results_heuristic.json").exists():
        h = json.loads((p4 / "results_heuristic.json").read_text(encoding="utf-8"))
        for name in ("popularity", "same_as_previous", "type_prior"):
            if name in h:
                refs[name] = h[name]
    if (p4 / "results_mf.json").exists():
        refs["mf_v1"] = json.loads((p4 / "results_mf.json").read_text(encoding="utf-8"))
    combined = {**refs, **results}
    _markdown(combined, out / "summary_phase5.md")

    manifest = {
        "generated_at": now_iso(),
        "git_commit": git_commit(Path(__file__).resolve().parents[1]),
        "inputs": {},
        "outputs": {},
        "seed": 2026,
        "protocol": "Filtered primary; Full supplementary; Natural primary; Type-balanced sensitivity",
    }
    for rel in (Path("phase4/training_pairs.parquet"),
                Path("phase4/id_map_items.parquet"),
                Path("phase4/id_map_users.parquet"),
                Path("phase3/samples_natural_test.parquet"),
                Path("phase3/samples_balanced_test.parquet")):
        p = root / rel
        h, size = sha256_file(p)
        manifest["inputs"][str(rel)] = {"size": size, "sha256": h}
    for p in sorted(out.glob("*")):
        if p.is_file():
            manifest["outputs"][p.name] = p.stat().st_size
    write_json(out / "manifest_phase5.json", manifest)
    print("[phase5] done", flush=True)
    return 0


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    raise SystemExit(main())
