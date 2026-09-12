"""排序指标：HR@k / NDCG@k / MRR / AUC（rank-based，单 positive + 99 negative）。"""
import numpy as np


def hr_at_k(ranks, k):
    ranks = np.asarray(ranks, dtype=float)
    return float((ranks <= k).mean()) if len(ranks) else 0.0


def ndcg_at_k(ranks, k):
    ranks = np.asarray(ranks, dtype=float)
    if not len(ranks):
        return 0.0
    gains = np.where(ranks <= k, 1.0 / np.log2(ranks + 1.0), 0.0)
    return float(gains.mean())


def mrr(ranks):
    ranks = np.asarray(ranks, dtype=float)
    return float((1.0 / ranks).mean()) if len(ranks) else 0.0


def summarize(ranks, aucs):
    """ranks：每个 test 样本 positive 的 1-based 排名；aucs：每个样本的 AUC。返回指标 dict。"""
    ranks = np.asarray(ranks, dtype=float)
    return {
        "HR@1": hr_at_k(ranks, 1),
        "HR@5": hr_at_k(ranks, 5),
        "HR@10": hr_at_k(ranks, 10),
        "NDCG@1": ndcg_at_k(ranks, 1),
        "NDCG@5": ndcg_at_k(ranks, 5),
        "NDCG@10": ndcg_at_k(ranks, 10),
        "MRR": mrr(ranks),
        "AUC": float(np.mean(aucs)) if len(aucs) else 0.0,
    }
