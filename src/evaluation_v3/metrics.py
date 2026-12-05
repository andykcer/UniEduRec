"""Ranking metrics for the V3 1:99 sampled evaluation.

Rank definition: 1 + number of negatives with score strictly greater than the
positive (ties favor the positive). Misses are represented as +inf.
"""
from __future__ import annotations

import numpy as np


def ranks_to_metrics(ranks, ks=(5, 10)) -> dict:
    ranks = np.asarray(list(ranks), dtype=np.float64)
    n = len(ranks)
    out = {"n": int(n)}
    if n == 0:
        for k in ks:
            out[f"HR@{k}"] = 0.0
            out[f"NDCG@{k}"] = 0.0
        out["MRR"] = 0.0
        return out
    finite = np.isfinite(ranks)
    for k in ks:
        out[f"HR@{k}"] = float(np.mean(ranks <= k))
        gains = np.where(ranks <= k, 1.0 / np.log2(ranks + 1.0), 0.0)
        out[f"NDCG@{k}"] = float(np.mean(gains))
    out["MRR"] = float(np.mean(np.where(finite, 1.0 / ranks, 0.0)))
    return out


def rank_from_scores(pos_score: float, neg_scores) -> float:
    neg = np.asarray(neg_scores, dtype=np.float64)
    return float(1 + np.sum(neg > pos_score))
