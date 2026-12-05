"""Evaluate a resource scorer on the fixed Phase 3 1:99 sample files.

Scorer interface:
    score(user_ids, prev_types, item_ids, item_types) -> np.ndarray

All arrays are flattened over (target, candidate) pairs in row-major order:
for each target row, candidates = [positive] + 99 negatives.

Protocols:
    filtered   : positive_eligible & ~is_repeat_target
    non_repeat : ~is_repeat_target; ineligible positives are misses
    full       : all targets; ineligible or repeated positives are misses
"""
from __future__ import annotations

import collections
import json
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

from .metrics import ranks_to_metrics


def _slice_key(prev_type, target_type) -> str:
    p = "N" if prev_type is None else ("V" if int(prev_type) == 0 else "P")
    t = "V" if int(target_type) == 0 else "P"
    return p + t


def evaluate_scorer(scorer, sample_path: Path, ks=(5, 10), batch_size: int = 2048,
                    keep_ranks: bool = False) -> dict:
    pf = pq.ParquetFile(sample_path)
    cols = ["user_id", "event_idx", "target_type", "target_item", "prev_type",
            "is_repeat_target", "positive_eligible", "neg_items", "neg_types"]

    ranks = []
    eligible = []
    repeat = []
    target_types = []
    slices = []
    n_rows = 0

    for batch in pf.iter_batches(batch_size=batch_size, columns=cols):
        d = batch.to_pydict()
        B = len(d["user_id"])
        if B == 0:
            continue
        user_flat = []
        prev_flat = []
        event_flat = []
        item_flat = []
        type_flat = []
        cand_counts = []
        for i in range(B):
            uid = d["user_id"][i]
            tt = int(d["target_type"][i])
            ti = d["target_item"][i]
            pt = d["prev_type"][i]
            ev = int(d["event_idx"][i])
            negs = d["neg_items"][i]
            nts = d["neg_types"][i]
            cands_items = [ti] + list(negs)
            cands_types = [tt] + [int(x) for x in nts]
            cand_counts.append(len(cands_items))
            user_flat.extend([uid] * len(cands_items))
            prev_flat.extend([pt] * len(cands_items))
            event_flat.extend([ev] * len(cands_items))
            item_flat.extend(cands_items)
            type_flat.extend(cands_types)
        scores = np.asarray(scorer.score(user_flat, prev_flat, event_flat,
                                         item_flat, type_flat), dtype=np.float64)
        # all rows have 1 + 99 candidates by construction
        assert len(set(cand_counts)) == 1, "ragged candidate counts are not supported"
        C = cand_counts[0]
        scores = scores.reshape(B, C)
        pos = scores[:, 0]
        neg = scores[:, 1:]
        r = 1 + np.sum(neg > pos[:, None], axis=1)

        ranks.extend(r.tolist())
        eligible.extend(bool(x) for x in d["positive_eligible"])
        repeat.extend(bool(x) for x in d["is_repeat_target"])
        target_types.extend(int(x) for x in d["target_type"])
        slices.extend(_slice_key(d["prev_type"][i], d["target_type"][i]) for i in range(B))
        n_rows += B

    ranks = np.asarray(ranks, dtype=np.float64)
    eligible = np.asarray(eligible, dtype=bool)
    repeat = np.asarray(repeat, dtype=bool)
    target_types = np.asarray(target_types, dtype=np.int8)
    slices = np.asarray(slices)

    masks = {
        "filtered": eligible & ~repeat,
        "non_repeat": ~repeat,
        "full": np.ones(n_rows, dtype=bool),
    }
    protocol_data = {}
    for name, mask in masks.items():
        if name == "filtered":
            r = ranks[mask].copy()
            tt = target_types[mask]
            sl = slices[mask]
        elif name == "non_repeat":
            r = ranks[mask].copy()
            r[~eligible[mask]] = np.inf
            tt = target_types[mask]
            sl = slices[mask]
        else:
            r = ranks.copy()
            invalid = (~eligible) | repeat
            r[invalid] = np.inf
            tt = target_types
            sl = slices
        protocol_data[name] = (r, tt, sl)

    results = {"n_targets": n_rows, "protocols": {}}
    for name, (r, tt, sl) in protocol_data.items():
        out = {"all": ranks_to_metrics(r, ks)}
        out["video"] = ranks_to_metrics(r[tt == 0], ks)
        out["problem"] = ranks_to_metrics(r[tt == 1], ks)
        for s in ("VV", "VP", "PV", "PP"):
            out[s] = ranks_to_metrics(r[sl == s], ks)
        results["protocols"][name] = out

    results["coverage"] = {
        "total": int(n_rows),
        "eligible": int(eligible.sum()),
        "repeat": int(repeat.sum()),
        "ineligible": int((~eligible).sum()),
        "non_repeat": int((~repeat).sum()),
        "filtered": int((eligible & ~repeat).sum()),
        "cold_start_non_repeat": int((~eligible & ~repeat).sum()),
        "video_total": int((target_types == 0).sum()),
        "problem_total": int((target_types == 1).sum()),
        "video_eligible_non_repeat": int(((target_types == 0) & eligible & ~repeat).sum()),
        "problem_eligible_non_repeat": int(((target_types == 1) & eligible & ~repeat).sum()),
    }
    if keep_ranks:
        results["_ranks"] = ranks.tolist()
        results["_eligible"] = eligible.tolist()
        results["_repeat"] = repeat.tolist()
        results["_target_types"] = target_types.tolist()
        results["_slices"] = slices.tolist()
    return results


def save_results(path: Path, results: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
