r"""Phase 8D orchestrator: 4 models x 3 paired seeds, sequential.

Usage:
  python scripts/phase8d_run_all.py --preflight-only
  python scripts/phase8d_run_all.py
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import statistics
import sys
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.baselines.sequence_models import load_id_maps
from src.evaluation_v3.evaluate import evaluate_scorer
from src.model_v3.uniedurec import UniEduRecConfig, UniEduRecModel, UniEduRecScorer
from src.model_v3.phase8.data import build_m1a_arrays
from src.model_v3.phase8.flex_model import FeatureConfig, FlexUniEduRecModel
from src.model_v3.phase8.m1a_scorer import M1aScorer
from src.model_v3.phase8.side_features import build_side_maps

ROOT = Path("data/processed/v3")
OUT = ROOT / "phase8d_factorial_experiments"
LOGDIR = Path("logs/phase8d_factorial")
SEEDS = [2026, 2027, 2028]
MODELS = [
    ("M0_baseline", FeatureConfig(False, False), "base"),
    ("M1a_S_side_only", FeatureConfig(True, False), "flex"),
    ("M1a_T_time_only", FeatureConfig(False, True), "flex"),
    ("M1a_Full", FeatureConfig(True, True), "flex"),
]
FROZEN = [ROOT / "phase2" / "events_s0.parquet",
          ROOT / "phase3" / "samples_natural_valid.parquet",
          ROOT / "phase3" / "samples_natural_test.parquet",
          ROOT / "phase3" / "candidate_pool.parquet"]


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def pop_bucket(c):
    if c is None or c <= 0: return "0"
    if c == 1: return "1"
    if c <= 5: return "2-5"
    if c <= 20: return "6-20"
    if c <= 100: return "21-100"
    if c <= 1000: return "101-1000"
    return ">1000"


def pos_bucket(n):
    if n == 0: return "0"
    if n == 1: return "1"
    if n <= 5: return "2-5"
    if n <= 20: return "6-20"
    if n <= 100: return "21-100"
    return ">100"


def aggregate_slices(recs):
    def agg(rows):
        if not rows: return {"N": 0}
        return {"N": len(rows),
                "HR@5": float(np.mean([r["HR@5"] for r in rows])),
                "NDCG@5": float(np.mean([r["NDCG@5"] for r in rows])),
                "MRR": float(np.mean([r["MRR"] for r in rows]))}
    out = {"popularity": {}, "train_pos": {}, "cold_start": {}}
    byp = {}; byt = {}
    for r in recs:
        byp.setdefault(pop_bucket(r["target_popularity"]), []).append(r)
        byt.setdefault(pos_bucket(r["train_pos_count"]), []).append(r)
    for k in sorted(byp): out["popularity"][k] = agg(byp[k])
    for k in sorted(byt): out["train_pos"][k] = agg(byt[k])
    out["cold_start"] = agg([r for r in recs if r["train_pos_count"] == 0])
    return out


def build_model(kind, feature, data, ci, ei, n_courses, n_exercises, seed):
    """Construct model and enforce common-init equality."""
    cfg = UniEduRecConfig(epochs=3, batch_size=128, max_len=50, seed=seed, max_train_records=None)
    torch.manual_seed(seed); np.random.seed(seed)
    base = UniEduRecModel(data["n_items"], data["n_users"], cfg)
    common = {k: v.detach().clone() for k, v in base.state_dict().items()}
    if kind == "base":
        torch.manual_seed(seed)
        model = UniEduRecModel(data["n_items"], data["n_users"], cfg)
        model.load_state_dict(common)
        own = model.state_dict()
        diff = max(float((own[k].float() - v.float()).abs().max()) for k, v in common.items())
        extra = []
    else:
        torch.manual_seed(seed)
        model = FlexUniEduRecModel(data["n_items"], data["n_users"], cfg, feature,
                                   torch.from_numpy(ci), torch.from_numpy(ei),
                                   n_courses, n_exercises, extra_seed=seed)
        own = model.state_dict()
        for k, v in common.items():
            if k in own and own[k].shape == v.shape: own[k].copy_(v)
        diff = max(float((own[k].float() - v.float()).abs().max()) for k, v in common.items() if k in own)
        extra = sorted([k for k in own if k not in common])
    return model, {"common_keys": len(common), "max_abs_diff": diff,
                   "extra_keys": extra, "seed": seed, "feature": asdict(feature),
                   "model_kind": kind}, cfg


def score_batch(model, kind, data, idxs, device):
    cand = torch.cat([torch.from_numpy(data["pos"][idxs]).unsqueeze(1),
                      torch.from_numpy(data["neg"][idxs])], 1).to(device)
    ct = torch.cat([torch.from_numpy(data["pos_types"][idxs]).unsqueeze(1),
                    torch.from_numpy(data["neg_types"][idxs])], 1).to(device)
    if kind == "base":
        return model.score_candidates(
            torch.from_numpy(data["uidx"][idxs]).long().to(device),
            torch.from_numpy(data["vi"][idxs]).long().to(device),
            torch.from_numpy(data["vt"][idxs]).long().to(device),
            torch.from_numpy(data["vm"][idxs]).to(device),
            torch.from_numpy(data["pi"][idxs]).long().to(device),
            torch.from_numpy(data["pt"][idxs]).long().to(device),
            torch.from_numpy(data["pm"][idxs]).to(device), cand, ct)
    return model.score_candidates(
        torch.from_numpy(data["uidx"][idxs]).long().to(device),
        torch.from_numpy(data["vi"][idxs]).long().to(device),
        torch.from_numpy(data["vt"][idxs]).long().to(device),
        torch.from_numpy(data["vm"][idxs]).to(device),
        torch.from_numpy(data["va"][idxs]).long().to(device),
        torch.from_numpy(data["pi"][idxs]).long().to(device),
        torch.from_numpy(data["pt"][idxs]).long().to(device),
        torch.from_numpy(data["pm"][idxs]).to(device),
        torch.from_numpy(data["pa"][idxs]).long().to(device), cand, ct)


def make_scorer(model, kind, data, events3, device):
    if kind == "base":
        return UniEduRecScorer(model, data["key2idx"], events3, data["user2idx"], device,
                               max_len=model.cfg.max_len)
    return M1aScorer(model, data["key2idx"], data["events"], data["user2idx"], device,
                     max_len=model.cfg.max_len)


def per_target_slices(scorer, test_rows, meta):
    recs = []
    for start in range(0, len(test_rows), 256):
        batch = test_rows[start:start + 256]
        uf=[]; pf=[]; ef=[]; itf=[]; tyf=[]
        for r in batch:
            cand = [r["target_item"]] + list(r["neg_items"])
            ct = [int(r["target_type"])] + [int(x) for x in r["neg_types"]]
            uf += [r["user_id"]] * len(cand); pf += [r["prev_type"]] * len(cand)
            ef += [r["event_idx"]] * len(cand); itf += cand; tyf += ct
        s = np.asarray(scorer.score(uf, pf, ef, itf, tyf), dtype=float).reshape(len(batch), 100)
        for i, r in enumerate(batch):
            pos = float(s[i, 0]); neg = s[i, 1:]
            rank = 1 + int((neg > pos).sum())
            m = meta.get((r["user_id"], r["event_idx"], r["target_item"]), {})
            recs.append({"target_popularity": m.get("target_popularity", 0),
                         "train_pos_count": m.get("train_pos_count", 0),
                         "HR@5": int(rank <= 5),
                         "NDCG@5": 1.0 / math.log2(rank + 1) if rank <= 5 else 0.0,
                         "MRR": 1.0 / rank})
    return aggregate_slices(recs)


def run_training(entry, seed, data, ci, ei, n_courses, n_exercises,
                 events3, device, video_rows, meta):
    name, feature, kind = entry
    out = OUT / name / f"seed_{seed}"; out.mkdir(parents=True, exist_ok=True)
    if (out / "best.pt").exists():
        raise RuntimeError(f"refusing to overwrite {out / 'best.pt'}")
    model, init_audit, cfg = build_model(kind, feature, data, ci, ei, n_courses, n_exercises, seed)
    if init_audit["max_abs_diff"] != 0.0:
        raise RuntimeError(f"init audit failed {name} seed={seed}: {init_audit}")
    with open(out / "initialization_audit.json", "w", encoding="utf-8") as f:
        json.dump(init_audit, f, ensure_ascii=False, indent=2)
    model.to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    N = len(data["uids"])
    log = {"model": name, "seed": seed, "feature": asdict(feature), "init_audit": init_audit,
           "config": cfg.__dict__, "records": N, "epochs": [], "best_epoch": None,
           "best_val_hr5": -1.0, "params": sum(p.numel() for p in model.parameters())}
    best_state = None; best_epoch = None; best_val = -1.0
    val_path = ROOT / "phase3" / "samples_natural_valid.parquet"
    for epoch in range(1, 4):
        t0 = time.time()
        torch.cuda.reset_peak_memory_stats()
        order = np.random.RandomState(seed + epoch - 1).permutation(N)
        total = 0.0; steps = 0; grad_checks = 0
        model.train()
        for start in range(0, N, cfg.batch_size):
            idxs = order[start:start + cfg.batch_size]
            scores = score_batch(model, kind, data, idxs, device)
            loss = -F.logsigmoid(scores[:, :1] - scores[:, 1:]).mean()
            if not torch.isfinite(loss) or not torch.isfinite(scores).all():
                raise RuntimeError(f"non-finite loss/scores {name} seed={seed} epoch={epoch} step={steps}")
            opt.zero_grad(); loss.backward()
            if steps % 500 == 0:
                grad_checks += 1
                for p in model.parameters():
                    if p.grad is not None and not torch.isfinite(p.grad).all():
                        raise RuntimeError(f"non-finite grad {name} seed={seed} epoch={epoch} step={steps}")
            opt.step(); total += loss.item(); steps += 1
            if steps % 1000 == 0:
                print(f"[train] {name} seed={seed} epoch={epoch} step={steps} "
                      f"bpr={loss.item():.4f} elapsed={time.time()-t0:.0f}s", flush=True)
        train_loss = total / max(1, steps)
        if any(not torch.isfinite(p).all() for p in model.parameters()):
            raise RuntimeError(f"non-finite params {name} seed={seed}")
        model.eval()
        scorer = make_scorer(model, kind, data, events3, device)
        val = evaluate_scorer(scorer, val_path, batch_size=256)
        vm = val["protocols"]["filtered"]["all"]
        peak = int(torch.cuda.max_memory_allocated() / 1024**2)
        e = {"epoch": epoch, "train_loss": train_loss, "seconds": round(time.time()-t0, 1),
             "val": vm, "grad_checks": grad_checks, "gpu_peak_allocated_MiB": peak}
        log["epochs"].append(e)
        print(f"[epoch] {name} seed={seed} epoch={epoch} loss={train_loss:.4f} "
              f"val_hr5={vm['HR@5']:.4f} seconds={e['seconds']}", flush=True)
        state = {"model": model.state_dict(), "config": cfg.__dict__,
                 "feature": asdict(feature), "model_kind": kind,
                 "n_items": data["n_items"], "n_users": data["n_users"],
                 "n_courses": n_courses, "n_exercises": n_exercises,
                 "params": log["params"]}
        torch.save(state, out / "last.pt")
        if vm["HR@5"] > best_val:
            best_val = vm["HR@5"]; best_epoch = epoch; best_state = state
            torch.save(state, out / "best.pt")
    model.load_state_dict(best_state["model"])
    model.eval()
    test_path = ROOT / "phase3" / "samples_natural_test.parquet"
    torch.cuda.reset_peak_memory_stats()
    t_test = time.time()
    scorer = make_scorer(model, kind, data, events3, device)
    test = evaluate_scorer(scorer, test_path, batch_size=256)
    test_seconds = time.time() - t_test
    test_peak = int(torch.cuda.max_memory_allocated() / 1024**2)
    t_slice = time.time()
    slices = per_target_slices(scorer, video_rows, meta)
    slice_seconds = time.time() - t_slice
    log.update({"best_epoch": best_epoch, "best_val_hr5": best_val,
                "test": test, "test_seconds": test_seconds, "test_peak_allocated_MiB": test_peak,
                "slice_seconds": slice_seconds, "slices": slices,
                "train_seconds": sum(e["seconds"] for e in log["epochs"])})
    with open(out / "training_log.json", "w", encoding="utf-8") as f:
        json.dump(log, f, ensure_ascii=False, indent=2)
    return {"model": name, "seed": seed, "best_epoch": best_epoch,
            "best_val_hr5": best_val, "params": log["params"],
            "test": test, "test_seconds": test_seconds, "test_peak_allocated_MiB": test_peak,
            "slices": slices, "init_audit": init_audit,
            "train_seconds": sum(e["seconds"] for e in log["epochs"]),
            "epochs": log["epochs"]}


def preflight(data, ci, ei, n_courses, n_exercises, device):
    checks = []
    for name, feature, kind in MODELS:
        model, audit, cfg = build_model(kind, feature, data, ci, ei, n_courses, n_exercises, 2026)
        model.to(device).eval()
        idxs = np.arange(min(8, len(data["uids"])))
        with torch.no_grad():
            s = score_batch(model, kind, data, idxs, device)
        checks.append({"model": name, "feature": asdict(feature), "params": sum(p.numel() for p in model.parameters()),
                       "audit": audit, "forward_shape": list(s.shape),
                       "finite": bool(torch.isfinite(s).all())})
        del model
        torch.cuda.empty_cache()
    if not all(c["finite"] and c["audit"]["max_abs_diff"] == 0.0 for c in checks):
        raise RuntimeError("preflight model/init check failed")
    return checks


def summarize():
    runs = []
    for name, _, _ in MODELS:
        for seed in SEEDS:
            p = OUT / name / f"seed_{seed}" / "training_log.json"
            if not p.exists(): continue
            runs.append(json.load(open(p, encoding="utf-8")))
    by = {(r["model"], r["seed"]): r for r in runs}
    summary = {}
    for name, _, _ in MODELS:
        rs = [by[(name, s)] for s in SEEDS if (name, s) in by]
        if not rs: continue
        mets = ["HR@5", "HR@10", "NDCG@5", "NDCG@10", "MRR"]
        summary[name] = {"N": len(rs), "test": {},
                         "train_seconds": [], "params": rs[0]["params"]}
        for k in mets:
            vals = [r["test"]["protocols"]["filtered"]["all"][k] for r in rs]
            summary[name]["test"][k] = {"values": vals, "mean": float(np.mean(vals)),
                                        "std": float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0}
        for k in ("video", "problem"):
            vals = [r["test"]["protocols"]["filtered"][k]["HR@5"] for r in rs]
            summary[name].setdefault(k, {})["HR@5"] = {"values": vals, "mean": float(np.mean(vals)),
                                                        "std": float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0}
        for tr in ("VV", "VP", "PV", "PP"):
            vals = [r["test"]["protocols"]["filtered"][tr]["HR@5"] for r in rs]
            summary[name].setdefault("transitions", {})[tr] = {"values": vals, "mean": float(np.mean(vals)),
                                                                 "std": float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0}
        summary[name]["train_seconds"] = [r.get("train_seconds", sum(e.get("seconds", 0) for e in r.get("epochs", []))) for r in rs]
        summary[name]["test_seconds"] = [r["test_seconds"] for r in rs]
        summary[name]["test_peak_MiB"] = [r["test_peak_allocated_MiB"] for r in rs]
    # paired contrasts
    contrasts = {
        "side_no_time": ("M1a_S_side_only", "M0_baseline"),
        "side_with_time": ("M1a_Full", "M1a_T_time_only"),
        "time_no_side": ("M1a_T_time_only", "M0_baseline"),
        "time_with_side": ("M1a_Full", "M1a_S_side_only"),
        "full_vs_m0": ("M1a_Full", "M0_baseline"),
    }
    paired = {}
    for label, (a, b) in contrasts.items():
        paired[label] = {}
        for k in ("HR@5", "HR@10", "NDCG@5", "NDCG@10", "MRR"):
            if a not in summary or b not in summary: continue
            diffs = [by[(a, s)]["test"]["protocols"]["filtered"]["all"][k] -
                     by[(b, s)]["test"]["protocols"]["filtered"]["all"][k]
                     for s in SEEDS if (a, s) in by and (b, s) in by]
            paired[label][k] = {"values": [a - b for a, b in zip(
                summary[a]["test"][k]["values"], summary[b]["test"][k]["values"])],
                "mean": float(np.mean(diffs)), "std": float(np.std(diffs, ddof=1)) if len(diffs) > 1 else 0.0,
                "positive_seeds": int(sum(d > 0 for d in diffs)), "n": len(diffs)}
    # interaction Full - S - T + M0
    interaction = {}
    if all(x in summary for x in ("M1a_Full", "M1a_S_side_only", "M1a_T_time_only", "M0_baseline")):
        for k in ("HR@5", "HR@10", "NDCG@5", "NDCG@10", "MRR"):
            vals = [by[("M1a_Full", s)]["test"]["protocols"]["filtered"]["all"][k]
                    - by[("M1a_S_side_only", s)]["test"]["protocols"]["filtered"]["all"][k]
                    - by[("M1a_T_time_only", s)]["test"]["protocols"]["filtered"]["all"][k]
                    + by[("M0_baseline", s)]["test"]["protocols"]["filtered"]["all"][k]
                    for s in SEEDS]
            interaction[k] = {"values": vals, "mean": float(np.mean(vals)),
                              "std": float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0}
    summary["_paired"] = paired; summary["_interaction"] = interaction
    with open(OUT / "summary" / "summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    return summary, runs


def main() -> int:
    global ROOT, OUT, LOGDIR, FROZEN
    ap = argparse.ArgumentParser()
    ap.add_argument("--preflight-only", action="store_true")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--data-root", default="data/processed/v3")
    ap.add_argument("--out-dir", default=None)
    ap.add_argument("--log-dir", default="logs/phase8d_factorial")
    args = ap.parse_args()
    ROOT = Path(args.data_root)
    OUT = Path(args.out_dir) if args.out_dir else ROOT / "phase8d_factorial_experiments"
    LOGDIR = Path(args.log_dir)
    FROZEN = [ROOT / "phase2" / "events_s0.parquet",
              ROOT / "phase3" / "samples_natural_valid.parquet",
              ROOT / "phase3" / "samples_natural_test.parquet",
              ROOT / "phase3" / "candidate_pool.parquet"]
    OUT.mkdir(parents=True, exist_ok=True); LOGDIR.mkdir(parents=True, exist_ok=True)
    (OUT / "summary").mkdir(exist_ok=True)
    old_manifest = None
    if not args.preflight_only and (OUT / "manifest.json").exists():
        if not args.resume:
            print("[abort] manifest exists; refusing to overwrite existing Phase8D run", flush=True)
            return 2
        old_manifest = json.load(open(OUT / "manifest.json", encoding="utf-8"))
        if old_manifest.get("status") == "completed":
            print("[abort] manifest already completed", flush=True)
            return 2
    before = {str(p): sha256(p) for p in FROZEN}
    key2idx, _, n_items = load_id_maps(ROOT)
    ci, ei, n_courses, n_exercises, side_stats = build_side_maps(ROOT, key2idx, n_items)
    ci = ci.numpy(); ei = ei.numpy()
    print(f"[data] courses={n_courses} exercises={n_exercises}; building arrays", flush=True)
    data = build_m1a_arrays(ROOT, UniEduRecConfig(epochs=3, batch_size=128, max_len=50))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.cuda.manual_seed_all(2026)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        torch.use_deterministic_algorithms(True, warn_only=True)
    events3 = {u: (a, b, c) for u, (a, b, c, _, _) in data["events"].items()}
    pre = preflight(data, ci, ei, n_courses, n_exercises, device)
    with open(OUT / "preflight.json", "w", encoding="utf-8") as f:
        json.dump({"checks": pre, "device": str(device), "side_stats": side_stats,
                   "data_records": len(data["uids"]),
                   "frozen_sha256_before": before}, f, ensure_ascii=False, indent=2)
    print(json.dumps(pre, ensure_ascii=False, indent=2), flush=True)
    if args.preflight_only:
        print("[preflight] passed; no training launched", flush=True)
        return 0
    # Optional research slice metadata; training/evaluation does not require it.
    meta_path = ROOT / "phase6_video_representation_diagnostics" / "video_target_enriched.parquet"
    meta = ({ (r["user_id"], r["event_idx"], r["target_item"]): r
              for r in pq.read_table(meta_path).to_pylist() }
            if meta_path.exists() else {})
    test_rows = pq.read_table(ROOT / "phase3" / "samples_natural_test.parquet",
                              columns=["user_id", "event_idx", "target_type", "prev_type",
                                       "target_item", "neg_items", "neg_types",
                                       "positive_eligible", "is_repeat_target"]).to_pylist()
    video_rows = [r for r in test_rows if int(r["target_type"]) == 0 and
                  r["positive_eligible"] and not r["is_repeat_target"]]
    manifest = old_manifest or {"seed": SEEDS, "models": [m[0] for m in MODELS], "status": "running",
                                "frozen_sha256_before": before, "completed": []}
    manifest["status"] = "running"; manifest.pop("error", None)
    manifest.setdefault("completed", [])
    def save_manifest():
        with open(OUT / "manifest.json", "w", encoding="utf-8") as f:
            json.dump(manifest, f, ensure_ascii=False, indent=2)
    save_manifest()
    results = []
    try:
        for entry in MODELS:
            name = entry[0]
            model_results = []
            for seed in SEEDS:
                t0 = time.time()
                run_log = OUT / name / f"seed_{seed}" / "training_log.json"
                run_best = OUT / name / f"seed_{seed}" / "best.pt"
                if args.resume and run_log.exists() and run_best.exists():
                    print(f"[skip] {name} seed={seed} existing completed artifacts", flush=True)
                    continue
                print(f"[run] {name} seed={seed}", flush=True)
                r = run_training(entry, seed, data, ci, ei, n_courses, n_exercises,
                                 events3, device, video_rows, meta)
                r["wall_seconds"] = round(time.time() - t0, 1)
                results.append(r); model_results.append(r)
                manifest["completed"].append({"model": name, "seed": seed,
                                              "best_epoch": r["best_epoch"],
                                              "best_val_hr5": r["best_val_hr5"],
                                              "test_hr5": r["test"]["protocols"]["filtered"]["all"]["HR@5"]})
                save_manifest()
                print(f"[done] {name} seed={seed} best_epoch={r['best_epoch']} "
                      f"test_hr5={r['test']['protocols']['filtered']['all']['HR@5']:.4f}", flush=True)
            # per-model summary after 3 seeds
            summary, _ = summarize()
            with open(OUT / name / "model_summary.json", "w", encoding="utf-8") as f:
                json.dump({k: v for k, v in summary.items() if not k.startswith("_")}, f,
                          ensure_ascii=False, indent=2)
        summary, runs = summarize()
        after = {str(p): sha256(p) for p in FROZEN}
        manifest.update({"status": "completed", "frozen_sha256_after": after,
                         "frozen_unchanged": before == after, "runs": results,
                         "summary_path": str(OUT / "summary" / "summary.json")})
        save_manifest()
        print("[done] all 12 runs", flush=True)
        return 0
    except Exception as e:
        manifest.update({"status": "failed", "error": repr(e),
                         "completed": manifest.get("completed", []),
                         "last_run": time.strftime("%Y-%m-%d %H:%M:%S")})
        save_manifest()
        print(f"[FAILED] {repr(e)}", flush=True)
        raise


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    raise SystemExit(main())
