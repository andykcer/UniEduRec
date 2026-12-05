"""Phase 6: UniEduRec candidate-aware multi-query, small-scale validation."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.model_v3.uniedurec import (
    UniEduRecConfig, UniEduRecScorer, train_uniedurec,
)
from src.evaluation_v3.evaluate import evaluate_scorer
from src.data_mooccubex.parquet_utils import git_commit, now_iso, sha256_file, write_json


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=r"data/processed/v3")
    ap.add_argument("--train-records", type=int, default=20_000)
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--batch-size", type=int, default=128)
    args = ap.parse_args()
    root = Path(args.root)
    out = root / "phase6"
    out.mkdir(parents=True, exist_ok=True)
    cfg = UniEduRecConfig(max_train_records=args.train_records,
                          epochs=args.epochs, batch_size=args.batch_size)
    print(f"[phase6] training UniEduRec records={cfg.max_train_records} epochs={cfg.epochs}", flush=True)
    tr = train_uniedurec(root, out, cfg)
    scorer = UniEduRecScorer(tr["model"], tr["key2idx"], tr["events"],
                             tr["user2idx"], tr["device"], max_len=cfg.max_len)
    paths = {
        "natural": root / "phase3" / "samples_natural_test.parquet",
        "balanced": root / "phase3" / "samples_balanced_test.parquet",
    }
    results = {}
    for name, path in paths.items():
        print(f"[phase6] evaluating {name} ...", flush=True)
        results[name] = evaluate_scorer(scorer, path, batch_size=args.batch_size)
    write_json(out / "results_uniedurec.json", results)

    summary = {
        "model": "uniedurec",
        "config": tr["config"],
        "training": tr["stats"],
        "results": results,
        "notes": [
            "Candidate-aware multi-query over both histories; single scoring head.",
            "BPR over 1 positive + 4 sampled negatives.",
            "Small-scale correctness run; not final tuning.",
        ],
    }
    write_json(out / "summary_phase6.json", summary)
    manifest = {
        "generated_at": now_iso(),
        "git_commit": git_commit(Path(__file__).resolve().parents[1]),
        "inputs": {},
        "outputs": {},
        "seed": 2026,
    }
    for rel in (Path("phase4/training_pairs.parquet"), Path("phase4/id_map_items.parquet"),
                Path("phase4/id_map_users.parquet"),
                Path("phase3/samples_natural_test.parquet"),
                Path("phase3/samples_balanced_test.parquet")):
        p = root / rel; h, size = sha256_file(p)
        manifest["inputs"][str(rel)] = {"size": size, "sha256": h}
    for p in sorted(out.glob("*")):
        if p.is_file(): manifest["outputs"][p.name] = p.stat().st_size
    write_json(out / "manifest_phase6.json", manifest)
    print("[phase6] done", flush=True)
    return 0


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    raise SystemExit(main())
