r"""Task B: checkpoint audit + unified Validation/Test evaluation (sequential)."""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.baselines.mf import MFModel, MFScorer
from src.baselines.sequence_models import (
    DualStreamModel, DualStreamScorer, SASRecModel, SASRecScorer, SeqConfig,
    load_events, load_id_maps,
)
from src.evaluation_v3.evaluate import evaluate_scorer
from src.model_v3.course_mapping import build_course_index
from src.model_v3.uniedurec import UniEduRecConfig, UniEduRecModel, UniEduRecScorer
from src.model_v3.uniedurec_course import UniEduRecCourseModel


def main() -> int:
    root = Path(r"data/processed/v3")
    out = root / "phase6_7_baseline_reassessment"; out.mkdir(parents=True, exist_ok=True)
    key2idx, _, n_items = load_id_maps(root)
    events = load_events(root, key2idx)
    users = __import__("pyarrow.parquet", fromlist=["read_table"]).read_table(
        root / "phase4" / "id_map_users.parquet").to_pylist()
    user2idx = {r["user_id"]: int(r["user_idx"]) for r in users}
    course_idx, n_courses, _, _, _ = build_course_index(root, key2idx, n_items)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    val_path = root / "phase3" / "samples_natural_valid.parquet"
    test_path = root / "phase3" / "samples_natural_test.parquet"

    specs = [
        ("sasrec_full", root / "phase5_full" / "sasrec_full_best.pt", "sasrec",
         20000, "first 20k validation", False, True),
        ("dualstream_full", root / "phase5_full" / "dualstream_full_best.pt", "dual",
         20000, "first 20k validation", False, True),
        ("mf_v2", root / "phase5" / "mf_v2.pt", "mf",
         None, "final model; no epoch selection", False, True),
        ("uniedurec_phase6", root / "phase6_full" / "uniedurec_best.pt", "uniedurec",
         315815, "full validation", True, True),
        ("course_phase6_5", root / "phase6_5_course_enhanced" / "uniedurec_course_best.pt", "course",
         315815, "full validation", True, True),
    ]
    for seed in (2026, 2027, 2028):
        for kind in ("baseline", "course"):
            specs.append((f"{kind}_seed{seed}",
                          root / "phase6_6_multiseed_3seed" / f"seed_{seed}" / kind / "best.pt",
                          kind if kind == "course" else "uniedurec",
                          315815, "full validation", True, False))

    audit = []
    for name, path, kind, selection_n, protocol, recoverable, do_val in specs:
        audit.append({"model": name, "checkpoint": str(path), "exists": path.exists(),
                      "has_all_epoch_weights": False,
                      "selection_targets": selection_n,
                      "selection_protocol": protocol,
                      "recoverable_full_validation": recoverable})

    results = {}
    for name, path, kind, selection_n, protocol, recoverable, do_val in specs:
        print(f"[eval] {name}", flush=True)
        ck = torch.load(path, map_location="cpu")
        if kind == "sasrec":
            cfg = SeqConfig(**ck["config"]); model = SASRecModel(ck["n_items"], cfg)
            model.load_state_dict(ck["model"]); model.to(device).eval()
            sc = SASRecScorer(model, key2idx, events, device, max_len=cfg.max_len)
        elif kind == "dual":
            cfg = SeqConfig(**ck["config"]); model = DualStreamModel(ck["n_items"], cfg)
            model.load_state_dict(ck["model"]); model.to(device).eval()
            sc = DualStreamScorer(model, key2idx, events, device, max_len=cfg.max_len)
        elif kind == "mf":
            model = MFModel(ck["n_users"], ck["n_items"], ck["dim"])
            model.load_state_dict(ck["model"]); model.to(device).eval()
            sc = MFScorer(model, key2idx, user2idx, device, typed=True)
        elif kind == "course":
            cfg = UniEduRecConfig(**ck["config"])
            model = UniEduRecCourseModel(ck["n_items"], ck["n_users"], cfg,
                                         course_idx, ck["n_courses"], ck["alpha"])
            model.load_state_dict(ck["model"]); model.to(device).eval()
            sc = UniEduRecScorer(model, key2idx, events, user2idx, device, max_len=cfg.max_len)
        else:
            cfg = UniEduRecConfig(**ck["config"])
            model = UniEduRecModel(ck["n_items"], ck["n_users"], cfg)
            model.load_state_dict(ck["model"]); model.to(device).eval()
            sc = UniEduRecScorer(model, key2idx, events, user2idx, device, max_len=cfg.max_len)
        test = evaluate_scorer(sc, test_path, batch_size=256)
        val = evaluate_scorer(sc, val_path, batch_size=256) if do_val else None
        results[name] = {"validation": val, "test": test}
        with open(out / f"eval_{name}.json", "w", encoding="utf-8") as f:
            json.dump(results[name], f, ensure_ascii=False)
        del sc, model
        if torch.cuda.is_available(): torch.cuda.empty_cache()

    with open(out / "checkpoint_audit.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(audit[0].keys())); w.writeheader(); w.writerows(audit)

    rows_epoch = []
    def add_log(path, model, selection_n, protocol):
        if not path.exists(): return
        d = json.load(open(path, encoding="utf-8"))
        epochs = d.get("epochs") or d.get("stats", {}).get("epochs", [])
        for e in epochs:
            val = e.get("val_filtered") or e.get("val")
            hr = val.get("HR@5") if isinstance(val, dict) else e.get("val_hr5")
            rows_epoch.append({"model": model, "epoch": e.get("epoch"),
                               "val_HR@5": hr, "selection_targets": selection_n,
                               "selection_protocol": protocol, "seconds": e.get("seconds")})
    add_log(root / "phase5_full" / "convergence_sasrec.json", "sasrec_full", 20000, "first 20k")
    add_log(root / "phase5_full" / "convergence_dualstream.json", "dualstream_full", 20000, "first 20k")
    add_log(root / "phase6_full" / "training_log.json", "uniedurec_phase6", 315815, "full")
    add_log(root / "phase6_5_course_enhanced" / "training_log.json", "course_phase6_5", 315815, "full")
    for seed in (2026, 2027, 2028):
        for kind in ("baseline", "course"):
            add_log(root / "phase6_6_multiseed_3seed" / f"seed_{seed}" / kind / "training_log.json",
                    f"{kind}_seed{seed}", 315815, "full")
    with open(out / "validation_per_epoch.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["model", "epoch", "val_HR@5", "selection_targets",
                                          "selection_protocol", "seconds"]); w.writeheader(); w.writerows(rows_epoch)

    best_epoch = {}; best_val = {}
    def read_best(path, name):
        if not path.exists(): return
        d = json.load(open(path, encoding="utf-8")); st = d.get("stats")
        if st: best_epoch[name] = st.get("best_epoch"); best_val[name] = st.get("best_val_hr5")
        else: best_epoch[name] = d.get("best_epoch"); best_val[name] = d.get("best_val_hr5")
    def read_training(path, name):
        if not path.exists(): return
        d = json.load(open(path, encoding="utf-8")); e = d.get("best_epoch")
        if e is None: return
        best_epoch[name] = e
        ep = next((x for x in d.get("epochs", []) if x.get("epoch") == e), None)
        if ep:
            v = ep.get("val_filtered") or ep.get("val")
            if isinstance(v, dict): best_val[name] = v.get("HR@5")
    read_best(root / "phase5_full" / "convergence_sasrec.json", "sasrec_full")
    read_best(root / "phase5_full" / "convergence_dualstream.json", "dualstream_full")
    read_training(root / "phase6_full" / "training_log.json", "uniedurec_phase6")
    read_training(root / "phase6_5_course_enhanced" / "training_log.json", "course_phase6_5")
    for seed in (2026, 2027, 2028):
        for kind in ("baseline", "course"):
            read_training(root / "phase6_6_multiseed_3seed" / f"seed_{seed}" / kind / "training_log.json",
                          f"{kind}_seed{seed}")

    selected = []; test_rows = []
    for name, path, kind, selection_n, protocol, recoverable, do_val in specs:
        r = results[name]; t = r["test"]["protocols"]["filtered"]
        v = r["validation"]["protocols"]["filtered"]["all"] if r["validation"] else None
        vh = v["HR@5"] if v else best_val.get(name)
        selected.append({"model": name, "selected_epoch": best_epoch.get(name),
                         "validation_HR@5": vh, "selection_protocol": protocol})
        test_rows.append({"model": name, "test_HR@5": t["all"]["HR@5"], "test_HR@10": t["all"]["HR@10"],
                          "test_NDCG@5": t["all"]["NDCG@5"], "test_NDCG@10": t["all"]["NDCG@10"],
                          "test_MRR": t["all"]["MRR"], "test_video_HR@5": t["video"]["HR@5"],
                          "test_problem_HR@5": t["problem"]["HR@5"]})
    with open(out / "selected_checkpoints.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(selected[0].keys())); w.writeheader(); w.writerows(selected)
    with open(out / "test_metrics_unified.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(test_rows[0].keys())); w.writeheader(); w.writerows(test_rows)

    original = {}
    def read_orig(path, keys, name):
        if not path.exists(): return
        d = json.load(open(path, encoding="utf-8")); cur = d
        for k in keys:
            if not isinstance(cur, dict) or k not in cur: return
            cur = cur[k]
        if isinstance(cur, dict): original[name] = cur
    read_orig(root / "phase5_full" / "convergence_sasrec.json",
              ["test_natural", "protocols", "filtered", "all"], "sasrec_full")
    read_orig(root / "phase5_full" / "convergence_dualstream.json",
              ["test_natural", "protocols", "filtered", "all"], "dualstream_full")
    read_orig(root / "phase5" / "results_mf_v2.json",
              ["natural", "protocols", "filtered", "all"], "mf_v2")
    read_orig(root / "phase6_full" / "test_metrics.json",
              ["natural", "protocols", "filtered", "all"], "uniedurec_phase6")
    read_orig(root / "phase6_5_course_enhanced" / "test_metrics.json",
              ["course", "natural", "protocols", "filtered", "all"], "course_phase6_5")
    psm = root / "phase6_6_multiseed_3seed" / "per_seed_metrics.json"
    if psm.exists():
        d = json.load(open(psm, encoding="utf-8"))
        for seed in ("2026", "2027", "2028"):
            for kind in ("baseline", "course"):
                original[f"{kind}_seed{seed}"] = d[seed][kind]["overall"]
    comp = []
    for row in test_rows:
        name = row["model"]; o = original.get(name)
        comp.append({"model": name,
                     "original_HR@5": o.get("HR@5") if o else None,
                     "unified_HR@5": row["test_HR@5"],
                     "diff_HR@5": (row["test_HR@5"] - o.get("HR@5")) if o else None,
                     "original_NDCG@5": o.get("NDCG@5") if o else None,
                     "unified_NDCG@5": row["test_NDCG@5"],
                     "original_MRR": o.get("MRR") if o else None,
                     "unified_MRR": row["test_MRR"],
                     "status": "match" if o and abs(row["test_HR@5"] - o.get("HR@5")) < 1e-9 else "check"})
    with open(out / "metric_reproduction_check.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(comp[0].keys())); w.writeheader(); w.writerows(comp)
    with open(out / "reassessment_manifest.json", "w", encoding="utf-8") as f:
        json.dump({"generated": "2026-12-01", "models": list(results),
                   "note": "SASRec/Dual best checkpoints selected on first 20k validation; no per-epoch weights, full-validation reselection impossible.",
                   "outputs": ["checkpoint_audit.csv", "validation_per_epoch.csv",
                                "selected_checkpoints.csv", "test_metrics_unified.csv",
                                "metric_reproduction_check.csv"]},
                  f, ensure_ascii=False, indent=2)
    print(json.dumps({r["model"]: r["test_HR@5"] for r in test_rows}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    raise SystemExit(main())
